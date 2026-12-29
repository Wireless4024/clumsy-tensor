"""Export the HF SmolLM3 MLP for tests/fixture.py."""
import argparse
from collections import Counter
import json
import operator
from pathlib import Path

import torch
import torch.nn.functional as functional
import transformers
from safetensors.torch import save_file
from torch.fx import Node, symbolic_trace
from transformers import SmolLM3ForCausalLM
from transformers.models.smollm3.modeling_smollm3 import SmolLM3MLP


def export_mlp(module):
    """Support the bias-free SiLU MLP; reject foreign operations rather than guess."""
    if type(module) is not SmolLM3MLP or module.config.hidden_act != "silu":
        raise ValueError("export requires the actual SiLU SmolLM3MLP")
    traced = symbolic_trace(module)
    inputs, nodes, outputs, values = [], [], [], {}
    for node in traced.graph.nodes:
        if node.op == "placeholder":
            if inputs:
                raise ValueError("MLP must have exactly one input")
            inputs.append({"name": "input", "shape": [None, module.hidden_size]})
            values[node] = {"source": "input", "index": 0}
            continue
        if node.op == "output":
            if len(node.args) != 1 or not isinstance(node.args[0], Node):
                raise ValueError("MLP must return one tensor")
            outputs.append(values[node.args[0]])
            continue
        if node.op == "call_module":
            child = traced.get_submodule(node.target)
            if type(child) is not torch.nn.Linear or child.bias is not None or len(node.args) != 1 or node.kwargs:
                raise ValueError(f"unsupported MLP module: {node.format_node()}")
            spec = {"kind": "clumsy.nn.linear", "version": 1, "scope": node.target,
                    "config": {"in_features": child.in_features, "out_features": child.out_features, "bias": False}}
        elif node.op == "call_function" and node.target is functional.silu:
            if len(node.args) != 1 or node.kwargs not in ({}, {"inplace": False}):
                raise ValueError("only non-mutating SiLU is supported")
            spec = {"kind": "clumsy.math.silu", "version": 3, "config": {"variant": "native"}}
        elif node.op == "call_function" and node.target is operator.mul:
            if len(node.args) != 2 or node.kwargs:
                raise ValueError("only tensor/tensor multiplication is supported")
            spec = {"kind": "clumsy.math.mul", "version": 1, "config": {}}
        else:
            raise ValueError(f"unsupported MLP operation: {node.format_node()}")
        if not all(isinstance(value, Node) for value in node.args):
            raise ValueError(f"unsupported MLP argument: {node.format_node()}")
        nodes.append({"name": node.name, "module": spec, "inputs": [values[value] for value in node.args]})
        values[node] = {"source": "node", "name": node.name}
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("MLP must have exactly one input and output")
    return {"kind": "clumsy.graph", "version": 1,
            "config": {"inputs": inputs, "nodes": nodes, "outputs": outputs,
                       "output_names": ["output"], "evaluation_only": True}}


def emit_rust_mlp(module, recipe):
    """Bind constructor dimensions explicitly; emit execution from the already lowered graph."""
    parameters = {name: getattr(module, name) for name in ("hidden_size", "intermediate_size")}
    if any(value <= 0 for value in parameters.values()):
        raise ValueError("SmolLM3 MLP dimensions must be positive")
    # These are constructor relationships, not an inference from equal dimension values.
    dimensions = {"gate_proj": ("hidden_size", "intermediate_size"),
                  "up_proj": ("hidden_size", "intermediate_size"),
                  "down_proj": ("intermediate_size", "hidden_size")}
    graph = recipe["config"]
    children, values, forward = {}, {}, []
    activation = None
    uses = Counter(value["name"] for node in graph["nodes"] for value in node["inputs"]
                   if value["source"] == "node")
    uses.update(value["name"] for value in graph["outputs"] if value["source"] == "node")

    def value(reference, borrow=False):
        if reference["source"] == "input":
            return "input"
        name = values[reference["name"]]
        return f"&{name}" if borrow else name

    for index, node in enumerate(graph["nodes"]):
        spec, inputs = node["module"], node["inputs"]
        identity = (spec["kind"], spec["version"])
        if identity == ("clumsy.nn.linear", 1):
            scope = spec["scope"]
            if scope not in dimensions:
                raise ValueError(f"missing constructor dimension binding for {scope}")
            source, target = dimensions[scope]
            expected = {"in_features": parameters[source], "out_features": parameters[target], "bias": False}
            if spec["config"] != expected:
                raise ValueError(f"Linear {scope} does not match its constructor dimension binding")
            children[scope] = f'projection(self.{source}.get(), self.{target}.get(), {scope}).await?'
            expression = f"self.{scope}.forward_single_t({value(inputs[0], borrow=True)}, train).await?"
        elif identity == ("clumsy.math.silu", 3):
            if spec["config"] != {"variant": "native"}:
                raise ValueError("the exported SiLU uses the native evaluator")
            activation = "clumsy.silu.native"
            expression = f"self.config.hidden_act.forward_single_t({value(inputs[0], borrow=True)}, train).await?"
        elif identity == ("clumsy.math.mul", 1):
            expression = f"{value(inputs[0])}.mul({value(inputs[1], borrow=True)}).await?"
        else:
            raise ValueError(f"unsupported Rust operation: {identity}")
        name = f"v{index}"
        forward.append(f"        let {name} = {expression};")
        if identity == ("clumsy.nn.linear", 1):
            forward.append(f"        observe({scope}, &{name});")
        values[node["name"]] = name
        # Release consumed intermediates rather than retaining the entire graph until return.
        for argument in inputs:
            if argument["source"] == "node":
                uses[argument["name"]] -= 1
                if uses[argument["name"]] == 0:
                    forward.append(f"        drop({value(argument)});")
    if activation is None:
        raise ValueError("the generated MLP requires a SiLU evaluator")
    result = graph["outputs"][0]
    forward.append(f"        Ok({value(result)}{'.clone()' if result['source'] == 'input' else ''})")
    key = f"{type(module).__module__}.{type(module).__qualname__}"
    typed = {"kind": key, "version": 2, "config": {**parameters, "hidden_act": activation}}
    scopes = ", ".join(children)
    names = ", ".join(f'"{name}"' for name in children)
    fields = "\n".join(f"    {name}: P," for name in children)
    loads = "\n".join(f"            {name}: {expression}," for name, expression in children.items())
    config_fields = "\n".join(f"    pub {name}: std::num::NonZeroUsize," for name in parameters)
    body = "\n".join(forward)
    rust = f'''//! Generated by tests/fixture.py from Transformers {transformers.__version__}; do not edit.
//! Constructor bindings are explicit; execution follows the exported FX graph.
// Upstream SmolLM3 topology: Copyright 2025 The HuggingFace Inc. team. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: FX-to-Rust topology translation, native configuration, scoped loading and trait wiring.
// See THIRD_PARTY_NOTICES.md and LICENSE-APACHE in this package.
use clumsy_nn::{{linear_b, Linear, Module, ModuleConfiguration, ModuleImpl, ModuleRegistry,
    Result, SerializableModule, Tensor, VarBuilder}};
use serde::{{Deserialize, Serialize}};

/// Bias-free gated MLP geometry and its checkpoint activation, not resident tensors.
/// `ModuleConfiguration::load` constructs the concrete MLP without a registry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MlpConfig {{
{config_fields}
    pub hidden_act: clumsy_nn::Activation,
}}

/// Concrete children and one Tensor result; no graph or registry is needed to execute it.
/// The last input dimension is `hidden_size`; leading dimensions may vary between calls.
#[derive(Debug)]
pub struct Mlp<P = Linear> {{
{fields}
    config: MlpConfig,
    tuning: Option<clumsy_nn::tuning::ProfileContext>,
}}
pub(crate) const PROJECTIONS: [&str; {len(children)}] = [{names}];
impl MlpConfig {{
    pub(crate) fn new(hidden_size: usize, intermediate_size: usize, hidden_act: clumsy_nn::Activation) -> Result<Self> {{
        Ok(Self {{hidden_size: hidden_size.try_into()?, intermediate_size: intermediate_size.try_into()?, hidden_act}})
    }}
    // Vision wraps each projection in checkpoint-supplied clipping bounds.
    pub(crate) async fn load_with<P>(self, variables: VarBuilder,
        projection: impl AsyncFn(usize, usize, VarBuilder) -> Result<P>) -> Result<Mlp<P>> {{
        let [{scopes}] = PROJECTIONS.map(|name| variables.pp(name));
        Ok(Mlp {{
            tuning: variables.tuning_context().cloned(),
{loads}
            config: self,
        }})
    }}
}}
impl ModuleConfiguration for MlpConfig {{
    type Module = Mlp;
    async fn load(self, variables: VarBuilder) -> Result<Mlp> {{
        self.load_with(variables, async |input, output, v| linear_b(input, output, false, v).await).await
    }}
}}
impl<P: Module<Output = Tensor>> Mlp<P> {{
    pub(crate) async fn forward_observed(&self, input: &Tensor, train: bool,
        [{scopes}]: [&str; {len(children)}], observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {{
{body}
    }}
}}
#[clumsy_nn::module]
impl ModuleImpl for Mlp {{
    fn tuning_context(&self) -> Option<&clumsy_nn::tuning::ProfileContext> {{
        self.tuning.as_ref()
    }}
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {{
        self.forward_observed(input, train, PROJECTIONS, &mut |_, _| {{}}).await
    }}
}}
impl SerializableModule for Mlp {{
    type Config = MlpConfig;
    const VERSION: u32 = 2;
    const KEY: &'static str = "{key}";
    fn config(&self) -> &Self::Config {{ &self.config }}
    async fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {{
        config.load(variables).await
    }}
}}
'''
    return rust, typed


def export(model_path, layer, tokens, lengths, output):
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if not tokens or not lengths or any(length < 1 or length > len(tokens) for length in lengths):
        raise ValueError("reference lengths must be nonempty prefixes of the supplied tokens")
    torch.set_num_threads(1)
    model = SmolLM3ForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval()
    if not 0 <= layer < len(model.model.layers):
        raise ValueError("layer index is outside the model")
    mlp = model.model.layers[layer].mlp
    recipe = export_mlp(mlp)
    rust, typed_recipe = emit_rust_mlp(mlp, recipe)
    observed = {}

    def record(_module, inputs, result):
        # The native batch-one model represents [tokens, width], not [1, tokens, width].
        observed["input"] = inputs[0][0].detach().contiguous().clone()
        observed["output"] = result[0].detach().contiguous().clone()

    handle = mlp.register_forward_hook(record)
    tensors = {}
    try:
        with torch.inference_mode():
            for length in lengths:
                model(input_ids=torch.tensor([tokens[:length]]), use_cache=False, logits_to_keep=1)
                tensors[f"input_{length}"] = observed["input"]
                tensors[f"output_{length}"] = observed["output"]
    finally:
        handle.remove()
    # Replay the actual module on saved bits, independently of the full-model call.
    with torch.inference_mode():
        for length in lengths:
            actual = mlp(tensors[f"input_{length}"].unsqueeze(0))[0]
            if not torch.equal(actual.view(torch.int32), tensors[f"output_{length}"].view(torch.int32)):
                raise ValueError("same-input HF MLP replay differs from the captured output")
    provenance = {"torch": torch.__version__, "transformers": transformers.__version__,
                  "checkpoint": str(model_path), "module": f"model.layers.{layer}.mlp",
                  "backend": "cpu", "dtype": "float32", "tokens": tokens, "lengths": lengths,
                  "same_input_replay_bit_identical": True}
    output.mkdir(parents=True)
    (output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    (output / "typed-recipe.json").write_text(json.dumps(typed_recipe, indent=2) + "\n")
    (output / "mlp.rs").write_text(rust)
    (output / "reference.json").write_text(json.dumps(provenance, indent=2) + "\n")
    save_file(tensors, str(output / "reference.safetensors"))
    print(f"MLP_EXPORTED nodes={len(recipe['config']['nodes'])} lengths={lengths} output={output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local HF checkpoint; never downloaded")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", required=True, help="comma-separated token IDs")
    parser.add_argument("--lengths", default="1,3,6", help="comma-separated prefix lengths for same-input references")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    export(args.model, args.layer, [int(value) for value in args.tokens.split(",")],
           [int(value) for value in args.lengths.split(",")], args.output)


if __name__ == "__main__":
    main()
