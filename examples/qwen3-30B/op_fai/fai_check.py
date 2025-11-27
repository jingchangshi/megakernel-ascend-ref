import numpy as np
import os
from dataclasses import dataclass
from typing import (
    Type,        # 解决当前错误
    Tuple,       # 用于 tensor_shape: Tuple[int, ...]
    List,        # 用于 tensor_shape: List[int]
    Union,       # 用于 Union[Tuple[int, ...], List[int]]
    Optional     # 若后续用到可添加，当前场景暂不需要
)
class TestFlashAttentionInfer():
    
    @dataclass
    class AttentionInputs:
        query: any
        key_cache: any
        value_cache: any
        block_tables: any
        q_seqlen_list: any
        k_seqlen_list: any
        global_mask: any
        mask_type: any
        shape_param: any

    @dataclass
    class GenDataParams:
        q_seqlen_list: list
        k_seqlen_list: list
        num_heads: int
        kv_heads: int
        head_size: int
        num_blocks: int
        block_size: int
        mask_type: int
        dtype: any
        kv_dtype: int
    
    @classmethod
    def check_attr(cls, batch: int, q_seqlen: int, kv_seqlen: int, num_blocks: int, block_size: int):
        if q_seqlen > kv_seqlen:
            logging("[ERROR] q_seqlen cannot exceed kv_seqlen.")
            sys.exit()

    @classmethod
    def group_matmul(cls, head, kv_head, left, right):
        group_num = head // kv_head
        score = None
        for i in range(kv_head):
            group_score = np.matmul(left[i * group_num:(i + 1) * group_num, :, :].astype(np.float32),
                                    right[i:(i + 1), :, :].astype(np.float32))
            if score is None:
                score = group_score
            else:
                score = np.concatenate((score, group_score), 0)
        return score

    @classmethod
    def softmax_numpy(cls, sim):
        row_max = np.max(sim, axis=-1, keepdims=True)
        sim_sub = sim - row_max
        sim_sub = np.exp(sim_sub)
        row_sum = np.sum(sim_sub, axis=-1, keepdims=True)
        soft_res = sim_sub / row_sum
        return soft_res

    def ref_masked_attention(self,
                             query,  # (q_seqlen, num_heads, head_size)
                             key,    # (k_seqlen, kv_heads, head_size)
                             value,
                             scale: float,
                             mask    # (q_seqlen, k_seqlen)
                             ):
        # Q * K.T
        query = query
        query = np.transpose(query, (1, 0, 2))
        key = np.transpose(key, (1, 2, 0))
        sim_high = self.group_matmul(query.shape[0], key.shape[0], query, key)  # (head_num, q_seqlen, k_seqlen)
        sim_high = sim_high * scale
        post_mask_factor = -3e38
        if mask is not None:
            sim_high = sim_high + (
                mask[:sim_high.shape[-2], :sim_high.shape[-1]]
            ).astype(np.float32) * post_mask_factor

        # softmax
        p_high = self.softmax_numpy(sim_high)
        p = p_high.astype(query.dtype)
        p_high = p_high.astype(np.float32)
        value = np.transpose(value, (1, 0, 2))

        out_high = self.group_matmul(query.shape[0], key.shape[0], p_high, value)
        out = self.group_matmul(query.shape[0], key.shape[0], p, value)
        out_high = np.transpose(out_high, (1, 0, 2))
        out = np.transpose(out, (1, 0, 2))
        out = out.astype(query.dtype)
        return out, out_high

    def ref_single_query_cached_kv_attention(self, attention_inputs: AttentionInputs,ref_output,data_path):
        num_heads = attention_inputs.shape_param.num_heads
        kv_heads = attention_inputs.shape_param.kv_heads
        head_size_qk = attention_inputs.shape_param.head_size
        head_size_vo = attention_inputs.shape_param.head_size
        block_size = attention_inputs.shape_param.block_size
        batch = len(attention_inputs.shape_param.q_seqlen_list)
        cu_seqlen = 0
        kv_seqlen_now = 0
        for i in range(batch):
            q_seqlen = int(attention_inputs.q_seqlen_list[i])
            k_seqlen = int(attention_inputs.k_seqlen_list[i])
            q = attention_inputs.query[cu_seqlen:(cu_seqlen + q_seqlen), :, :]
            keys = None
            values = None
            if attention_inputs.shape_param.kv_dtype == 1:
                keys = []
                values = []
                block_table = attention_inputs.block_tables[i]
                for j in range(k_seqlen): # j 每个k token拼接
                    block_number = int(block_table[j // block_size])
                    block_offset = j % block_size

                    k = attention_inputs.key_cache[block_number, block_offset, :, :]
                    k = k.reshape(kv_heads, head_size_qk)
                    keys.append(k)

                    v = attention_inputs.value_cache[block_number, block_offset, :, :]
                    v = v.reshape(kv_heads, head_size_vo)
                    values.append(v)
                keys = np.stack(keys, axis=0)
                values = np.stack(values, axis=0)
            elif attention_inputs.shape_param.kv_dtype == 0:
                keys = attention_inputs.key_cache[kv_seqlen_now: kv_seqlen_now + k_seqlen, :, :]
                values = attention_inputs.value_cache[kv_seqlen_now: kv_seqlen_now + k_seqlen, :, :]
                # import pdb;pdb.set_trace()
            scale = 1.0 / (head_size_qk ** 0.5)
            if attention_inputs.mask_type == 1:
                mask = attention_inputs.global_mask[cu_seqlen:(cu_seqlen + q_seqlen), :]
            else:
                mask = None
            out, out_high = self.ref_masked_attention(q, keys, values, scale, mask)  
            out = out.reshape(-1, num_heads, head_size_vo)
            out_high = out_high.reshape(-1, num_heads, head_size_vo)
            ref_output[cu_seqlen: cu_seqlen + q_seqlen, :, :] = out
            cu_seqlen += q_seqlen
            kv_seqlen_now += k_seqlen
        ref_output.astype(np.float32).tofile(os.path.join(data_path, "golden.bin"))  # 拼接为：data_path/golden.bin)
        return os.path.join(data_path, "golden.bin") 
        
    
    def read_file_to_list(self,file_path: str, dtype: Type[np.generic],tensor_shape: Union[Tuple[int, ...], List[int]]):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在：{file_path}")
        # 2. 验证 dtype 是有效的 numpy 类型
        if not isinstance(np.dtype(dtype), np.dtype):
            raise TypeError(f"无效的数据类型：{dtype}，请传入 numpy 基础类型（如 np.int32、np.float32）")
        with open(file_path, "rb") as f:
            data_bytes = f.read()
            if not data_bytes:
                raise ValueError(f"文件为空：{file_path}")
        data_array = np.frombuffer(data_bytes, dtype=dtype)
        expected_total_elems = np.prod(tensor_shape)  # num_tokens * num_heads * head_size_qk
        if len(data_array) != expected_total_elems:
            raise RuntimeError(
                f"张量形状不匹配：预期 {expected_total_elems} 个元素（形状 {tensor_shape}），"
                f"实际读取 {len(data_array)} 个元素（文件可能损坏或形状错误）"
            )
        tensor = data_array.reshape(tensor_shape)
        python_list = tensor.tolist()  # 关键转换：numpy 数组 → Python list
        return python_list

    def read_file_to_array(self,file_path: str, dtype: Type[np.generic],tensor_shape: Union[Tuple[int, ...], List[int]]):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在：{file_path}")
        # 2. 验证 dtype 是有效的 numpy 类型
        if not isinstance(np.dtype(dtype), np.dtype):
            raise TypeError(f"无效的数据类型：{dtype}，请传入 numpy 基础类型（如 np.int32、np.float32）")
        with open(file_path, "rb") as f:
            data_bytes = f.read()
            if not data_bytes:
                raise ValueError(f"文件为空：{file_path}")
        data_array = np.frombuffer(data_bytes, dtype=dtype)
        if (len(data_array)>=640):
            print(f"索引384的值: {data_array[640]}")
        expected_total_elems = np.prod(tensor_shape)  # num_tokens * num_heads * head_size_qk
        print(f"读取的长度是: {expected_total_elems}")
        if len(data_array) != expected_total_elems:
            raise RuntimeError(
                f"张量形状不匹配：预期 {expected_total_elems} 个元素（形状 {tensor_shape}），"
                f"实际读取 {len(data_array)} 个元素（文件可能损坏或形状错误）"
            )
        tensor = data_array.reshape(tensor_shape)
        return tensor


    def calc_data(self, gen_data_params: GenDataParams,data_path:str,input_paths: list[str]):
        head_size_qk = gen_data_params.head_size
        head_size_vo = gen_data_params.head_size
        num_tokens = np.array(gen_data_params.q_seqlen_list).sum()
        num_kv_tokens = np.array(gen_data_params.k_seqlen_list).sum()
        print(f"num_tokens: {num_tokens}")
        print(f"num_kv_tokens: {num_kv_tokens}")
        batch_size = len(gen_data_params.q_seqlen_list)
        max_k_seqlen = max(gen_data_params.k_seqlen_list)
        print(f"max_k_seqlen: {max_k_seqlen}")
        print(f"query input_paths: {input_paths[2]}")
        #query = self.read_file_to_array("/home/y00648680/megakernel/examples/fai/data/q.bin",gen_data_params.dtype,tensor_shape = (num_tokens, gen_data_params.num_heads, head_size_qk))
        query = self.read_file_to_array(input_paths[2],gen_data_params.dtype,tensor_shape = (num_tokens, gen_data_params.num_heads, head_size_qk))
        block_tables = []   # (num_tokens, max_num_blocks_per_seq）
        key_cache = None
        value_cache = None
        if gen_data_params.kv_dtype == 1:
            print(f"key input_paths: {input_paths[3]}")
            '''
            key_cache = self.read_file_to_array("/home/y00648680/megakernel/examples/fai/data/k.bin",gen_data_params.dtype,tensor_shape=( 
            gen_data_params.num_blocks,
            gen_data_params.block_size,
            gen_data_params.kv_heads,
            head_size_qk
            ))
            '''
            key_cache = self.read_file_to_array(input_paths[3],gen_data_params.dtype,tensor_shape=( 
            gen_data_params.num_blocks,
            gen_data_params.block_size,
            gen_data_params.kv_heads,
            head_size_qk
            ))
            print(f"value input_paths: {input_paths[4]}")
            #value_cache = self.read_file_to_array("/home/y00648680/megakernel/examples/fai/data/v.bin",gen_data_params.dtype,tensor_shape=(gen_data_params.num_blocks, gen_data_params.block_size,gen_data_params.kv_heads, head_size_vo))
            value_cache = self.read_file_to_array(input_paths[4],gen_data_params.dtype,tensor_shape=(gen_data_params.num_blocks, gen_data_params.block_size,gen_data_params.kv_heads, head_size_vo))
            max_num_blocks_per_seq = (max_k_seqlen + gen_data_params.block_size - 1) // gen_data_params.block_size
            print(f"max_num_blocks_per_seq: {max_num_blocks_per_seq}")
            #block_tables = self.read_file_to_array("/home/y00648680/megakernel/examples/fai/data/block_table.bin",np.int32,tensor_shape=(batch_size,max_num_blocks_per_seq)) # 16
            block_tables = self.read_file_to_array(input_paths[6],np.int32,tensor_shape=(batch_size,max_num_blocks_per_seq)) # 16
            print(f"BlockTable: {block_tables}")
        if gen_data_params.mask_type == 1:
            mask = self.read_file_to_array(input_paths[5],gen_data_params.dtype,tensor_shape=(num_tokens,max_k_seqlen)) # 1 * 2048
            mask = np.zeros(shape=(num_tokens, max_k_seqlen)).astype(gen_data_params.dtype)
            is_all_zero = (mask.max() == 0)
            print(f"Bmask: {is_all_zero}") # 1*2048全0
        elif gen_data_params.mask_type == 0:
            mask = None
        shape_out = (num_tokens, gen_data_params.num_heads, head_size_vo)
        ref_output = np.zeros(shape_out, dtype=np.float32)
        attention_inputs = self.AttentionInputs(query, key_cache, value_cache, block_tables, gen_data_params.q_seqlen_list, gen_data_params.k_seqlen_list, mask, gen_data_params.mask_type, gen_data_params)
        return self.ref_single_query_cached_kv_attention(
            attention_inputs,
            ref_output,
            data_path,
        )
        

def attention_cpu(
    input_paths: list[str],
    batch: int,
    num_heads: int,
    kv_heads: int,
    embedding_size: int,
    block_size: int,
    data_path: str
    ): #放入全部的入参信息: 仅仅load
    print("进入Attention计算！！！！！！")
    print(f"batch: {batch}")
    print(f"num_heads: {num_heads}")
    print(f"kv_heads: {kv_heads}")
    print(f"embedding_size: {embedding_size}")
    print(f"block_size: {block_size}")
    testObj = TestFlashAttentionInfer()
    for path in input_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"输入文件不存在：{path}")
    q_string = input_paths[0] 
    kv_string = input_paths[1] 
    q_seqlen_list = testObj.read_file_to_list(q_string,np.int64,tensor_shape=(batch))
    kv_seqlen_list = testObj.read_file_to_list(kv_string,np.int64,tensor_shape=(batch))
    max_kv_seqlen = max(kv_seqlen_list)
    print(f"max_kv_seqlen: {max_kv_seqlen}")
    num_blocks = batch * ((max_kv_seqlen + block_size - 1) // block_size)
    print(f"num_blocks: {num_blocks}")
    mask_type = 1
    kv_dtype = 1
    gen_data_params = testObj.GenDataParams(q_seqlen_list, kv_seqlen_list, num_heads, kv_heads, embedding_size, num_blocks, block_size, mask_type, np.float16, kv_dtype)
    output_str = testObj.calc_data(gen_data_params,data_path,input_paths)
    return output_str