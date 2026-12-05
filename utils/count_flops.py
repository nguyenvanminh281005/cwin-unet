import sys

import torch
import torch.nn as nn
import numpy as np

def get_model_complexity_info(model, input_res,
                              print_per_layer_stat=True,
                              as_strings=True,
                              input_constructor=None, ost=sys.stdout):
    assert type(input_res) is tuple
    assert len(input_res) >= 2
    flops_model = add_flops_counting_methods(model)
    flops_model.eval()
    flops_model.start_flops_count()
    if input_constructor:
        input = input_constructor(input_res)
        _ = flops_model(**input)
    else:
        try:
            batch = torch.ones(()).new_empty((1, *input_res),
                                             dtype=next(flops_model.parameters()).dtype,
                                             device=next(flops_model.parameters()).device)
        except StopIteration:
            batch = torch.ones(()).new_empty((1, *input_res))

        _ = flops_model(batch)

    flops_count = abs(flops_model.compute_average_flops_cost())
    params_count = get_model_parameters_number(flops_model)
    if print_per_layer_stat:
        print_model_with_flops(flops_model, flops_count, params_count, ost=ost)
    flops_model.stop_flops_count()

    if as_strings:
        return flops_to_string(flops_count), params_to_string(params_count)

    return flops_count, params_count


def flops_to_string(flops, units='GMac', precision=2):
    if units is None:
        if flops // 10**9 > 0:
            return str(round(flops / 10.**9, precision)) + ' GMac'
        elif flops // 10**6 > 0:
            return str(round(flops / 10.**6, precision)) + ' MMac'
        elif flops // 10**3 > 0:
            return str(round(flops / 10.**3, precision)) + ' KMac'
        else:
            return str(flops) + ' Mac'
    else:
        if units == 'GMac':
            return str(round(flops / 10.**9, precision)) + ' ' + units
        elif units == 'MMac':
            return str(round(flops / 10.**6, precision)) + ' ' + units
        elif units == 'KMac':
            return str(round(flops / 10.**3, precision)) + ' ' + units
        else:
            return str(flops) + ' Mac'

def params_to_string(params_num, units=None, precision=2):
    if units is None:
        if params_num // 10 ** 6 > 0:
            return str(round(params_num / 10 ** 6, 2)) + ' M'
        elif params_num // 10 ** 3:
            return str(round(params_num / 10 ** 3, 2)) + ' k'
        else:
            return str(params_num)
    else:
        if units == 'M':
            return str(round(params_num / 10.**6, precision)) + ' ' + units
        elif units == 'K':
            return str(round(params_num / 10.**3, precision)) + ' ' + units
        else:
            return str(params_num)

def print_model_with_flops(model, total_flops, total_params, units='GMac',
                           precision=3, ost=sys.stdout):

    def accumulate_params(self):
        return get_model_parameters_number(self)

    def accumulate_flops(self):
        if is_supported_instance(self):
            return self.__flops__ / model.__batch_counter__
        else:
            sum = 0
            for m in self.children():
                sum += m.accumulate_flops()
            return sum

    def flops_repr(self):
        accumulated_params_num = self.accumulate_params()
        accumulated_flops_cost = self.accumulate_flops()
        return ', '.join([params_to_string(accumulated_params_num, units='M', precision=precision),
                          '{:.3%} Params'.format(accumulated_params_num / total_params),
                          flops_to_string(accumulated_flops_cost, units=units, precision=precision),
                          '{:.3%} MACs'.format(accumulated_flops_cost / total_flops),
                          self.original_extra_repr()])

    def add_extra_repr(m):
        m.accumulate_flops = accumulate_flops.__get__(m)
        m.accumulate_params = accumulate_params.__get__(m)
        flops_extra_repr = flops_repr.__get__(m)
        if m.extra_repr != flops_extra_repr:
            m.original_extra_repr = m.extra_repr
            m.extra_repr = flops_extra_repr
            assert m.extra_repr != m.original_extra_repr

    def del_extra_repr(m):
        if hasattr(m, 'original_extra_repr'):
            m.extra_repr = m.original_extra_repr
            del m.original_extra_repr
        if hasattr(m, 'accumulate_flops'):
            del m.accumulate_flops

    model.apply(add_extra_repr)
    print(model, file=ost)
    model.apply(del_extra_repr)


def get_model_parameters_number(model):
    params_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params_num


def add_flops_counting_methods(net_main_module):
    # adding additional methods to the existing module object,
    # this is done this way so that each function has access to self object
    net_main_module.start_flops_count = start_flops_count.__get__(net_main_module)
    net_main_module.stop_flops_count = stop_flops_count.__get__(net_main_module)
    net_main_module.reset_flops_count = reset_flops_count.__get__(net_main_module)
    net_main_module.compute_average_flops_cost = compute_average_flops_cost.__get__(net_main_module)

    net_main_module.reset_flops_count()

    # Adding variables necessary for masked flops computation
    net_main_module.apply(add_flops_mask_variable_or_reset)

    return net_main_module


def compute_average_flops_cost(self):
    """
    A method that will be available after add_flops_counting_methods() is called
    on a desired net object.
    Returns current mean flops consumption per image.
    """

    batches_count = self.__batch_counter__
    flops_sum = 0
    for module in self.modules():
        if is_supported_instance(module):
            flops_sum += module.__flops__
        # else:
        #     print("there is not support moudle: {}".format(type(module).__name__))

    return flops_sum / batches_count


def start_flops_count(self):
    """
    A method that will be available after add_flops_counting_methods() is called
    on a desired net object.
    Activates the computation of mean flops consumption per image.
    Call it before you run the network.
    """
    add_batch_counter_hook_function(self)
    self.apply(add_flops_counter_hook_function)


def stop_flops_count(self):
    """
    A method that will be available after add_flops_counting_methods() is called
    on a desired net object.
    Stops computing the mean flops consumption per image.
    Call whenever you want to pause the computation.
    """
    remove_batch_counter_hook_function(self)
    self.apply(remove_flops_counter_hook_function)


def reset_flops_count(self):
    """
    A method that will be available after add_flops_counting_methods() is called
    on a desired net object.
    Resets statistics computed so far.
    """
    add_batch_counter_variables_or_reset(self)
    self.apply(add_flops_counter_variable_or_reset)


def add_flops_mask(module, mask):
    def add_flops_mask_func(module):
        if isinstance(module, torch.nn.Conv2d):
            module.__mask__ = mask
    module.apply(add_flops_mask_func)


def remove_flops_mask(module):
    module.apply(add_flops_mask_variable_or_reset)


# ---- Internal functions
def empty_flops_counter_hook(module, input, output):
    module.__flops__ += 0


def upsample_flops_counter_hook(module, input, output):
    output_size = output[0]
    batch_size = output_size.shape[0]
    output_elements_count = batch_size
    for val in output_size.shape[1:]:
        output_elements_count *= val
    module.__flops__ += int(output_elements_count)


def relu_flops_counter_hook(module, input, output):
    active_elements_count = output.numel()
    module.__flops__ += int(active_elements_count)


def linear_flops_counter_hook(module, input, output):
    input = input[0]
    output_last_dim = output.shape[-1]  # pytorch checks dimensions, so here we don't care much
    module.__flops__ += int(np.prod(input.shape) * output_last_dim)


def pool_flops_counter_hook(module, input, output):
    input = input[0]
    module.__flops__ += int(np.prod(input.shape))


def bn_flops_counter_hook(module, input, output):
    module.affine
    input = input[0]
    batch_flops = np.prod(input.shape)
    if module.affine:
        batch_flops *= 2
    module.__flops__ += int(batch_flops)

def bn_flops_counter_hook_gb(module, input, output):
    module.affine
    input = input[0]
    group=module.num_groups
    batch_flops = np.prod(input.shape)
    if module.affine:
        batch_flops *= 2
    module.__flops__ += (int(batch_flops)/group)


def deconv_flops_counter_hook(conv_module, input, output):
    # Can have multiple inputs, getting the first one
    input = input[0]

    batch_size = input.shape[0]
    input_height, input_width = input.shape[2:]

    kernel_height, kernel_width = conv_module.kernel_size
    dilation=conv_module.dilation[0]
    kernel_height,kernel_width=dilation*(kernel_height-1)+1,dilation*(kernel_width-1)+1
    in_channels = conv_module.in_channels
    out_channels = conv_module.out_channels
    groups = conv_module.groups

    filters_per_channel = out_channels // groups
    conv_per_position_flops = kernel_height * kernel_width * in_channels * filters_per_channel

    active_elements_count = batch_size * input_height * input_width
    overall_conv_flops = conv_per_position_flops * active_elements_count
    bias_flops = 0
    if conv_module.bias is not None:
        output_height, output_width = output.shape[2:]
        bias_flops = out_channels * batch_size * output_height * output_height
    overall_flops = overall_conv_flops + bias_flops

    conv_module.__flops__ += int(overall_flops)


def conv_flops_counter_hook(conv_module, input, output):
    # Can have multiple inputs, getting the first one
    input = input[0]

    batch_size = input.shape[0]
    output_height, output_width = output.shape[2:]
    output_dims = list(output.shape[2:])

    kernel_dims = list(conv_module.kernel_size)
    dilation=conv_module.dilation
    kernel_dims=[  dilation[0]*(i-1)+1 for i in kernel_dims]
    in_channels = conv_module.in_channels
    out_channels = conv_module.out_channels
    groups = conv_module.groups

    filters_per_channel = out_channels // groups
    conv_per_position_flops = np.prod(kernel_dims,dtype=np.float32)* in_channels * filters_per_channel
    active_elements_count = batch_size * np.prod(output_dims)

    if conv_module.__mask__ is not None:
        # (b, 1, h, w)
        flops_mask = conv_module.__mask__.expand(batch_size, 1, output_height, output_width)
        active_elements_count = flops_mask.sum()

    overall_conv_flops = conv_per_position_flops * active_elements_count

    bias_flops = 0

    if conv_module.bias is not None:

        bias_flops = out_channels * active_elements_count

    overall_flops = overall_conv_flops + bias_flops

    conv_module.__flops__ += int(overall_flops)


def batch_counter_hook(module, input, output):
    batch_size = 1
    if len(input) > 0:
        # Can have multiple inputs, getting the first one
        input = input[0]
        batch_size = len(input)
    else:
        pass
        print('Warning! No positional inputs found for a module, assuming batch size is 1.')
    module.__batch_counter__ += batch_size


def add_batch_counter_variables_or_reset(module):

    module.__batch_counter__ = 0


def add_batch_counter_hook_function(module):
    if hasattr(module, '__batch_counter_handle__'):
        return

    handle = module.register_forward_hook(batch_counter_hook)
    module.__batch_counter_handle__ = handle


def remove_batch_counter_hook_function(module):
    if hasattr(module, '__batch_counter_handle__'):
        module.__batch_counter_handle__.remove()
        del module.__batch_counter_handle__


def add_flops_counter_variable_or_reset(module):
    if is_supported_instance(module):
        module.__flops__ = 0


def mha_flops_counter_hook(module, input, output):
    """
    Calculates FLOPs for `torch.nn.MultiheadAttention`.
    
    According to standard Transformer FLOPs formula:
    φ_MSA(n, d) = 4nd² + 2n²d
    
    Components:
    1. Q projection: nd² (query_len * d * d)
    2. K projection: key_n * d² (key_len * d * d)
    3. V projection: key_n * d² (key_len * d * d)
    4. Attention map (Q @ K.T): n * key_n * d
    5. Self-attention (attn_weights @ V): n * key_n * d
    6. Output projection: nd² (n * d * d)
    
    For self-attention (n = key_n): Total = 4nd² + 2n²d
    
    Note: All projections (Q,K,V,output) use functional calls in PyTorch's MHA,
          not module.forward(), so we count everything here.
    """
    # input is (query, key, value, ...)
    query = input[0]

    if module.batch_first:
        # query shape: (batch_size, seq_len, embed_dim)
        batch_size, n, d = query.shape
    else:
        # query shape: (seq_len, batch_size, embed_dim)
        n, batch_size, d = query.shape

    # For self-attention, key_len is same as query_len
    key_n = n
    # For cross-attention, get seq_len from key
    if len(input) > 1 and input[1] is not None:
        key = input[1]
        if module.batch_first:
            key_n = key.shape[1]
        else:
            key_n = key.shape[0]

    # Q, K, V projections (implemented as in_proj_weight, not nn.Linear)
    # Q projection: (batch, n, d) @ (d, d) -> nd²
    # K projection: (batch, key_n, d) @ (d, d) -> key_n * d²
    # V projection: (batch, key_n, d) @ (d, d) -> key_n * d²
    flops = batch_size * n * d * d  # Q projection
    flops += batch_size * key_n * d * d  # K projection
    flops += batch_size * key_n * d * d  # V projection
    
    # FLOPs for Q @ K.T (batch_size * n * d * key_n)
    flops += batch_size * n * d * key_n
    
    # FLOPs for attn_weights @ V (batch_size * n * key_n * d)
    flops += batch_size * n * key_n * d
    
    # Output projection: (batch, n, d) @ (d, d) -> nd²
    # Note: out_proj uses functional call, not module.forward(), so we count it here
    flops += batch_size * n * d * d

    module.__flops__ += int(flops)


def swin_window_attention_flops_counter_hook(module, input, output):
    """
    Counts only the W-MSA/SW-MSA attention matrix multiplications (Q@K.T, attn@V).

    ── Formula verification vs. fix.md eq 4.4 ───────────────────────────────────
    fix.md defines per-block W-MSA cost as:
        φ_W-MSA(M, nw, d) = M * (4*nw*d² + 2*nw²*d)

    where M = num_windows, nw = tokens per window (= window_size²), d = embed dim.

    In our hook-based counter:
      • The nn.Linear(dim, 3*dim) "qkv" layer  → linear_flops_counter_hook:
            B_*nw * dim * 3*dim  =  B_*nw * 3*dim²   (Q+K+V projections)
        Combined over M windows (B_ = B*M):  M * 3*nw*d²
      • The nn.Linear(dim, dim) "proj" layer  → linear_flops_counter_hook:
            B_*nw * dim * dim    =  B_*nw * dim²      (output projection)
        Combined over M windows:  M * nw*d²
      • Total from linear hooks:  M * (3+1)*nw*d² = M * 4*nw*d²   ✓

      • Q @ K.T  + attn @ V  →  THIS hook:
            2 * B_ * nw * nw * C   (with B_ = B*M, C = d)
        Combined over M windows:  2 * B * M * nw² * d = M * 2*nw²*d   ✓

    Grand total = M*(4*nw*d² + 2*nw²*d)  ✓ matches fix.md eq 4.4 exactly.
    ─────────────────────────────────────────────────────────────────────────────

    Note: the MLP block (fix.md eq 4.5: M*8*nw*d²) is handled automatically
    because SwinTransformerBlock uses nn.Linear layers with 4× expansion, which
    are captured by linear_flops_counter_hook:
        fc1: B_*nw * d * (4d) = M*4*nw*d²
        fc2: B_*nw * (4d) * d = M*4*nw*d²    → total M*8*nw*d²  ✓

    No corrections needed — the existing hook infrastructure is correct.
    """
    x = input[0]
    batch_windows, num_tokens, channels = x.shape  # (B*M, nw, d)
    # 2 * B*M * nw * nw * d  =  M * 2*nw²*d  (per-batch)
    attention_flops = 2 * batch_windows * num_tokens * num_tokens * channels
    module.__flops__ += int(attention_flops)


CUSTOM_MODULES_MAPPING = {
    # hct_net.nas_model.Kp_Trans.SwinTransformer.WindowAttention
    # Keep this name-based to avoid importing model code from this utility.
    'WindowAttention': swin_window_attention_flops_counter_hook,
}


MODULES_MAPPING = {
    # convolutions
    torch.nn.Conv1d: conv_flops_counter_hook,
    torch.nn.Conv2d: conv_flops_counter_hook,
    torch.nn.Conv3d: conv_flops_counter_hook,
    # activations
    torch.nn.ReLU: relu_flops_counter_hook,
    torch.nn.PReLU: relu_flops_counter_hook,
    torch.nn.ELU: relu_flops_counter_hook,
    torch.nn.LeakyReLU: relu_flops_counter_hook,
    torch.nn.ReLU6: relu_flops_counter_hook,
    # poolings
    torch.nn.MaxPool1d: pool_flops_counter_hook,
    torch.nn.AvgPool1d: pool_flops_counter_hook,
    torch.nn.AvgPool2d: pool_flops_counter_hook,
    torch.nn.MaxPool2d: pool_flops_counter_hook,
    torch.nn.MaxPool3d: pool_flops_counter_hook,
    torch.nn.AvgPool3d: pool_flops_counter_hook,
    nn.AdaptiveMaxPool1d: pool_flops_counter_hook,
    nn.AdaptiveAvgPool1d: pool_flops_counter_hook,
    nn.AdaptiveMaxPool2d: pool_flops_counter_hook,
    nn.AdaptiveAvgPool2d: pool_flops_counter_hook,
    nn.AdaptiveMaxPool3d: pool_flops_counter_hook,
    nn.AdaptiveAvgPool3d: pool_flops_counter_hook,
    # BNs
    torch.nn.BatchNorm1d: bn_flops_counter_hook,
    torch.nn.BatchNorm2d: bn_flops_counter_hook,
    torch.nn.GroupNorm:bn_flops_counter_hook_gb,
    torch.nn.BatchNorm3d: bn_flops_counter_hook,
    # FC
    torch.nn.Linear: linear_flops_counter_hook,
    # Upscale
    torch.nn.Upsample: upsample_flops_counter_hook,
    # Deconvolution
    torch.nn.ConvTranspose2d: deconv_flops_counter_hook,
    # Attention
    torch.nn.MultiheadAttention: mha_flops_counter_hook,
}

# Mapping for isinstance checks (for subclasses like NonDynamicallyQuantizableLinear)
INSTANCE_MAPPING = [
    (torch.nn.Linear, linear_flops_counter_hook),
]


def is_supported_instance(module):
    if type(module) in MODULES_MAPPING:
        return True
    if module.__class__.__name__ in CUSTOM_MODULES_MAPPING:
        return True
    # Check for subclasses using isinstance
    for base_class, _ in INSTANCE_MAPPING:
        if isinstance(module, base_class):
            return True
    return False


def get_flops_hook(module):
    """Get the appropriate flops counter hook for a module."""
    if type(module) in MODULES_MAPPING:
        return MODULES_MAPPING[type(module)]
    custom_hook = CUSTOM_MODULES_MAPPING.get(module.__class__.__name__)
    if custom_hook is not None:
        return custom_hook
    # Check for subclasses using isinstance
    for base_class, hook in INSTANCE_MAPPING:
        if isinstance(module, base_class):
            return hook
    return None


def add_flops_counter_hook_function(module):
    if is_supported_instance(module):
        if hasattr(module, '__flops_handle__'):
            return
        hook = get_flops_hook(module)
        if hook:
            handle = module.register_forward_hook(hook)
            module.__flops_handle__ = handle

def remove_flops_counter_hook_function(module):
    if is_supported_instance(module):
        if hasattr(module, '__flops_handle__'):
            module.__flops_handle__.remove()
            del module.__flops_handle__
# --- Masked flops counting


# Also being run in the initialization
def add_flops_mask_variable_or_reset(module):
    if is_supported_instance(module):
        module.__mask__ = None