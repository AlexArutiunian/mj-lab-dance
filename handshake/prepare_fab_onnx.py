"""Prepare a fast-exported FAB ONNX graph for TensorRT without slow Torch folding."""
import argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort


def prepare(source: Path):
    from fab.trt_build import lower_static_scatter_add
    base=source.parent;basic=base/'body-basic.onnx'
    opts=ort.SessionOptions();opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath=str(basic)
    opts.add_session_config_entry('session.optimized_model_external_initializers_file_name','body-basic.data')
    opts.add_session_config_entry('session.optimized_model_external_initializers_min_size_in_bytes','1024')
    ort.InferenceSession(str(source),sess_options=opts,providers=['CPUExecutionProvider'])
    graph=onnx.shape_inference.infer_shapes(onnx.load(str(basic),load_external_data=False),data_prop=True)
    reports=lower_static_scatter_add(graph,base)
    initializers={i.name:i for i in graph.graph.initializer}
    shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in [*graph.graph.input,*graph.graph.value_info,*graph.graph.output]}
    def constant(name):return onnx.numpy_helper.to_array(initializers[name],base_dir=str(base))
    sequences={};nodes=[]
    for node in graph.graph.node:
        if node.op_type=='SplitToSequence':
            attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
            axis=attrs.get('axis',0);sizes=constant(node.input[1]);dimension=shapes[node.input[0]][axis]
            if sizes.ndim==0:
                size=int(sizes);sizes=[min(size,dimension-i) for i in range(0,dimension,size)]
            sizes=[int(x) for x in sizes]
            if sum(sizes)!=dimension or not attrs.get('keepdims',1):raise ValueError('Unsupported sequence split')
            outputs=[node.name+f'_part_{i}' for i in range(len(sizes))]
            name=node.name+'_split_sizes'
            graph.graph.initializer.append(onnx.numpy_helper.from_array(np.asarray(sizes,np.int64),name))
            nodes.append(onnx.helper.make_node('Split',[node.input[0],name],outputs,axis=axis,name=node.name+'_static'))
            sequences[node.output[0]]=outputs
        elif node.op_type=='SequenceAt':
            index=int(constant(node.input[1]))
            nodes.append(onnx.helper.make_node('Identity',[sequences[node.input[0]][index]],list(node.output),name=node.name+'_static'))
        else:nodes.append(node)
    del graph.graph.node[:];graph.graph.node.extend(nodes)
    infos=[v for v in graph.graph.value_info if v.name not in sequences]
    del graph.graph.value_info[:];graph.graph.value_info.extend(infos)
    output=base/'body-trt-compatible.onnx';onnx.save(graph,str(output))
    print({'output':str(output),'scatter_checks':reports,'static_sequences':len(sequences)},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path)
    prepare(parser.parse_args().source)
