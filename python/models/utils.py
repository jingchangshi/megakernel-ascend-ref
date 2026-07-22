from transformers import AutoModelForCausalLM, AutoConfig

@torch.no_grad()
def init_model_cpu(pretrained_model_name_or_path: str, dtype: torch.dtype):
    with torch.no_grad():
        print("Loading model from pre-trained weights. This may take a while...")
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            torch_dtype=dtype,
        )
        return model