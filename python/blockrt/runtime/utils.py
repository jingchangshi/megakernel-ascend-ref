import os
from typing import List

physical_devices = None


def get_current_stream(device:int = None) -> int:
    """
    Get stream for current device
    """
    # According to torch_npu, the content of a torch.npu.Stream is essentilly an rtStream_t
    from torch_npu._C import _npu_getCurrentRawStream
    return _npu_getCurrentRawStream(device)


def get_visible_physical_devices() -> List[int]:
    visible_env = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if not visible_env:
        return []
    
    physical_devices = []
    for part in visible_env.split(','):
        part = part.strip()
        if part.isdigit():
            physical_devices.append(int(part))
        else:
            break
    return physical_devices


def logical_to_physical(logic_id: int) -> int:
    global physical_devices
    if physical_devices is None:
        physical_devices = get_visible_physical_devices()
    
    if not physical_devices:
        return logic_id
    
    if logic_id < 0 or logic_id >= len(physical_devices):
        raise ValueError(f"logical {logic_id} invalid: [0, {len(physical_devices)})")
    
    return physical_devices[logic_id]