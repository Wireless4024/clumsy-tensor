//! Shared deterministic indexing-adjoint fixtures for CPU and native probes.
pub struct Case<I, T, O> {
    pub name: &'static str,
    pub indices: Vec<I>,
    pub gradient: Vec<T>,
    pub index_offset: usize,
    pub gradient_offset: usize,
    pub target: [usize; 2],
    pub axes: [u64; 8],
    pub axis: usize,
    pub count: usize,
    pub mode: u32,
    pub vector: bool,
    pub guard: O,
    pub expected: Vec<O>,
}

pub fn ordered_vector<I: Copy, T: Copy, O: Copy>(
    zero: I,
    sentinel: I,
    input: impl Fn(f64) -> T,
    output: impl Fn(f64) -> O,
) -> Case<I, T, O> {
    let mut indices = vec![zero; 9];
    indices[7] = sentinel;
    let mut gradient = vec![input(37.); 21];
    for (j, pair) in [[256., -256.], [1., 3.], [-256., 256.], [f64::NAN, f64::NAN]]
        .iter()
        .enumerate()
    {
        for (k, value) in pair.iter().enumerate() {
            gradient[1 + j * 5 + k * 2] = input(*value);
        }
    }
    Case {
        name: "ordered_vector",
        indices,
        gradient,
        index_offset: 1,
        gradient_offset: 1,
        target: [3, 2],
        axes: [3, 2, 4, 2, 5, 2, 2, 0],
        axis: 0,
        count: 4,
        mode: 0,
        vector: true,
        guard: output(37.),
        expected: [1., 3., 0., 0., 0., 0.].into_iter().map(output).collect(),
    }
}

pub fn cropped_gather(empty: bool) -> Case<i64, f32, f32> {
    let destination = 513;
    let selected = 257;
    let mut indices = vec![77; if empty { 0 } else { 700 + (selected - 1) * 2 + 3 }];
    let mut gradient = vec![37.; if empty { 0 } else { 600 + (selected - 1) * 2 + 3 }];
    let mut expected = vec![0.; 3 * destination];
    if !empty {
        for row in 0..2 {
            for j in 0..selected {
                let id = if j % 13 == 0 {
                    i64::MAX
                } else if j % 29 == 0 {
                    -1
                } else if row == 0 {
                    (j % 17) as i64
                } else {
                    ((j * 7) % destination) as i64
                };
                let value = if id == i64::MAX {
                    f32::NAN
                } else {
                    [1e20f32, 1., -1e20, 3., -2.][j % 5]
                };
                indices[1 + row * 700 + j * 2] = id;
                gradient[1 + row * 600 + j * 2] = value;
                if id >= 0 && id < destination as i64 {
                    expected[row * destination + id as usize] += value;
                }
            }
        }
    }
    Case {
        name: if empty {
            "cropped_empty_gather"
        } else {
            "cropped_strided_gather"
        },
        indices,
        gradient,
        index_offset: usize::from(!empty),
        gradient_offset: usize::from(!empty),
        target: [3, destination],
        axes: [
            3,
            destination as u64,
            if empty { 0 } else { 2 },
            selected as u64,
            if empty { 0 } else { 600 },
            if empty { 0 } else { 2 },
            if empty { 0 } else { 700 },
            if empty { 0 } else { 2 },
        ],
        axis: 1,
        count: selected,
        mode: 0,
        vector: false,
        guard: 37.,
        expected,
    }
}

pub fn empty_selection() -> Case<i64, f32, f32> {
    Case {
        name: "empty_selection",
        indices: Vec::new(),
        gradient: Vec::new(),
        index_offset: 0,
        gradient_offset: 0,
        target: [3, 2],
        axes: [3, 2, 0, 2, 2, 1, 1, 0],
        axis: 0,
        count: 0,
        mode: 0,
        vector: true,
        guard: 37.,
        expected: vec![0.; 6],
    }
}

pub fn modes(mode: u32) -> Case<i64, f32, f32> {
    let (n, gradient, expected) = match mode {
        0 => (3, vec![1., 2., 3., 4.], vec![2., 0., 4.]),
        1 => (4, vec![10., 20., 30.], vec![30., 10., 30., 0.]),
        2 => (4, vec![10., 20., 30.], vec![0., 10., 30., 0.]),
        3 => (3, vec![10., 20., 30.], vec![0., 20., 0.]),
        _ => unreachable!(),
    };
    let g = gradient.len();
    Case {
        name: "write_mode",
        indices: vec![2, 0, 2, i64::MAX],
        gradient,
        index_offset: 0,
        gradient_offset: 0,
        target: [1, n],
        axes: [1, n as u64, 1, g as u64, g as u64, 1, 0, 1],
        axis: 1,
        count: 4,
        mode,
        vector: true,
        guard: 37.,
        expected,
    }
}

pub fn overwrite_columns() -> impl Iterator<Item = Case<i64, f32, f32>> {
    // Independent strided ID lists disagree on the last writer. One extra
    // destination forces source fallback and a second base tile.
    let count = 256;
    [512, 513].into_iter().flat_map(move |bound| {
        let mut indices = vec![i64::MAX; 2 * count];
        let last = (bound - 1) as i64;
        indices[..4].copy_from_slice(&[last, 0, 0, last]);
        indices[2 * count - 2..].copy_from_slice(&[last, 0]);
        let mut gradient: Vec<_> = (0..2 * bound).map(|i| i as f32).collect();
        gradient[..2].copy_from_slice(&[-0., 4.]);
        gradient[2 * bound - 2..].copy_from_slice(&[5., f32::NAN]);
        let mut source = vec![0.; 2 * count];
        source[2..4].copy_from_slice(&[-0., f32::NAN]);
        source[2 * count - 2..].copy_from_slice(&[5., 4.]);
        let mut base = gradient.clone();
        base[..2].fill(0.);
        base[2 * bound - 2..].fill(0.);
        [(2, count, source), (3, bound, base)].map(|(mode, n, expected)| Case {
            name: "overwrite_columns",
            indices: indices.clone(),
            gradient: gradient.clone(),
            index_offset: 0,
            gradient_offset: 0,
            target: [n, 2],
            axes: [n as u64, 2, bound as u64, 2, 2, 1, 2, 1],
            axis: 0,
            count,
            mode,
            vector: false,
            guard: -7.,
            expected,
        })
    })
}

pub fn oversized_selection() -> Case<i64, f32, f32> {
    let count = 16_385;
    let indices: Vec<_> = (0..count)
        .map(|j| if j % 7 == 0 { i64::MAX } else { (j % 2) as i64 })
        .collect();
    let gradient: Vec<_> = indices
        .iter()
        .enumerate()
        .map(|(j, &id)| {
            if id == i64::MAX {
                f32::NAN
            } else {
                [1e20, 1., -1e20, 3.][j % 4]
            }
        })
        .collect();
    let mut expected = vec![0.; 3];
    for (&id, &value) in indices.iter().zip(&gradient) {
        if id != i64::MAX {
            expected[id as usize] += value;
        }
    }
    Case {
        name: "oversized_selection_fallback",
        indices,
        gradient,
        index_offset: 0,
        gradient_offset: 0,
        target: [1, 3],
        axes: [1, 3, 1, count as u64, count as u64, 1, 0, 1],
        axis: 1,
        count,
        mode: 0,
        vector: true,
        guard: 37.,
        expected,
    }
}
