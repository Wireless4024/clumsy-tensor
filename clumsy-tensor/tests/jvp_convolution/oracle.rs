//! Independent dense edge enumeration; no PreparedConv or production kernel.
use super::*;
use clumsy_tensor::operation::spatial;
#[derive(Clone, Debug)]
pub(super) struct Case {
    pub op: Operation,
    pub x: [usize; 4],
    pub w: [usize; 4],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [[usize; 2]; 2],
    pub groups: usize,
    pub output_padding: [usize; 2],
    pub causal: bool,
}
impl Case {
    pub fn one(&self) -> bool {
        matches!(self.op, Operation::Conv1 | Operation::Transpose1)
    }
    fn transposed(&self) -> bool {
        matches!(self.op, Operation::Transpose1 | Operation::Transpose2)
    }
    pub fn dims(&self, shape: [usize; 4]) -> Vec<usize> {
        if self.one() {
            vec![shape[0], shape[1], shape[3]]
        } else {
            shape.to_vec()
        }
    }
    pub fn output(&self) -> [usize; 4] {
        let mut out = [
            self.x[0],
            if self.transposed() {
                self.w[1] * self.groups
            } else {
                self.w[0]
            },
            0,
            0,
        ];
        for a in 0..2 {
            let effective = (self.w[a + 2] - 1) * self.dilation[a] + 1;
            out[a + 2] = if self.transposed() {
                if self.x[a + 2] == 0 {
                    0
                } else {
                    ((self.x[a + 2] - 1) * self.stride[a] + effective + self.output_padding[a])
                        .saturating_sub(self.padding[a][0] + self.padding[a][1])
                }
            } else {
                let padded = self.x[a + 2] + self.padding[a][0] + self.padding[a][1];
                if padded < effective {
                    0
                } else {
                    (padded - effective) / self.stride[a] + 1
                }
            };
        }
        out
    }
    pub async fn run(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        match self.op {
            Operation::Conv1 => {
                spatial::conv1d(
                    x,
                    w,
                    Conv1dConfig {
                        stride: self.stride[1],
                        dilation: self.dilation[1],
                        groups: self.groups,
                        padding: if self.causal {
                            Conv1dPadding::Causal
                        } else {
                            Conv1dPadding::Explicit(self.padding[1])
                        },
                    },
                )
                .await
            }
            Operation::Conv2 => {
                spatial::conv2d(
                    x,
                    w,
                    Conv2dConfig {
                        stride: self.stride,
                        dilation: self.dilation,
                        padding: self.padding,
                        groups: self.groups,
                    },
                )
                .await
            }
            Operation::Transpose1 => {
                spatial::conv_transpose1d(
                    x,
                    w,
                    ConvTranspose1dConfig {
                        stride: self.stride[1],
                        dilation: self.dilation[1],
                        padding: self.padding[1],
                        groups: self.groups,
                        output_padding: self.output_padding[1],
                    },
                )
                .await
            }
            Operation::Transpose2 => {
                spatial::conv_transpose2d(
                    x,
                    w,
                    ConvTranspose2dConfig {
                        stride: self.stride,
                        dilation: self.dilation,
                        padding: self.padding,
                        groups: self.groups,
                        output_padding: self.output_padding,
                    },
                )
                .await
            }
        }
    }
    // Enumerate input/tap/channel incidence, then solve for the output coordinate.
    // This differs from the production per-destination gathers and summation order.
    fn edges(&self, mut visit: impl FnMut(usize, usize, usize)) {
        let out = self.output();
        let ci = self.x[1] / self.groups;
        let co = out[1] / self.groups;
        let offset = |shape: [usize; 4], p: [usize; 4]| ((p[0] * shape[1] + p[1]) * shape[2] + p[2]) * shape[3] + p[3];
        for n in 0..self.x[0] {
            for group in 0..self.groups {
                for ic in 0..ci {
                    for oc in 0..co {
                        for iy in 0..self.x[2] {
                            for ix in 0..self.x[3] {
                                for ky in 0..self.w[2] {
                                    for kx in 0..self.w[3] {
                                        let mut at = [0; 2];
                                        let mut valid = true;
                                        for (a, (input, tap)) in [(iy, ky), (ix, kx)].into_iter().enumerate() {
                                            let coordinate = if self.transposed() {
                                                (input * self.stride[a] + tap * self.dilation[a]) as isize
                                                    - self.padding[a][0] as isize
                                            } else {
                                                let delta = (input + self.padding[a][0]) as isize
                                                    - (tap * self.dilation[a]) as isize;
                                                if delta < 0 || delta % self.stride[a] as isize != 0 {
                                                    valid = false;
                                                    break;
                                                }
                                                delta / self.stride[a] as isize
                                            };
                                            if coordinate < 0 || coordinate >= out[a + 2] as isize {
                                                valid = false;
                                                break;
                                            }
                                            at[a] = coordinate as usize;
                                        }
                                        if valid {
                                            let input_channel = group * ci + ic;
                                            let output_channel = group * co + oc;
                                            let wi = if self.transposed() {
                                                [input_channel, oc, ky, kx]
                                            } else {
                                                [output_channel, ic, ky, kx]
                                            };
                                            visit(
                                                offset(out, [n, output_channel, at[0], at[1]]),
                                                offset(self.x, [n, input_channel, iy, ix]),
                                                offset(self.w, wi),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    pub fn forward(&self, x: &[f64], w: &[f64]) -> Vec<f64> {
        let mut y = vec![0.; self.output().into_iter().product()];
        self.edges(|o, i, k| y[o] += x[i] * w[k]);
        y
    }
    pub fn adjoints(&self, x: &[f64], w: &[f64], g: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut a = vec![0.; x.len()];
        let mut b = vec![0.; w.len()];
        self.edges(|o, i, k| {
            a[i] += w[k] * g[o];
            b[k] += x[i] * g[o];
        });
        (a, b)
    }
}
pub(super) fn cases() -> Vec<Case> {
    vec![
        Case {
            op: Operation::Conv1,
            x: [2, 4, 1, 7],
            w: [6, 2, 1, 3],
            stride: [1, 2],
            dilation: [1, 2],
            padding: [[0, 0], [4, 0]],
            groups: 2,
            output_padding: [0, 0],
            causal: true,
        },
        Case {
            op: Operation::Conv1,
            x: [1, 2, 1, 6],
            w: [3, 2, 1, 2],
            stride: [1, 2],
            dilation: [1, 2],
            padding: [[0, 0], [0, 1]],
            groups: 1,
            output_padding: [0, 0],
            causal: false,
        },
        Case {
            op: Operation::Conv2,
            x: [2, 4, 4, 5],
            w: [6, 2, 2, 3],
            stride: [2, 2],
            dilation: [2, 1],
            padding: [[1, 0], [0, 2]],
            groups: 2,
            output_padding: [0, 0],
            causal: false,
        },
        Case {
            op: Operation::Transpose1,
            x: [2, 4, 1, 3],
            w: [4, 3, 1, 3],
            stride: [1, 2],
            dilation: [1, 2],
            padding: [[0, 0], [1, 2]],
            groups: 2,
            output_padding: [0, 1],
            causal: false,
        },
        Case {
            op: Operation::Transpose1,
            x: [1, 1, 1, 2],
            w: [1, 1, 1, 2],
            stride: [1, 1],
            dilation: [1, 2],
            padding: [[0, 0], [0, 1]],
            groups: 1,
            output_padding: [0, 1],
            causal: false,
        },
        Case {
            op: Operation::Transpose2,
            x: [2, 4, 3, 2],
            w: [4, 3, 2, 3],
            stride: [2, 3],
            dilation: [2, 1],
            padding: [[1, 0], [0, 2]],
            groups: 2,
            output_padding: [1, 2],
            causal: false,
        },
    ]
}
