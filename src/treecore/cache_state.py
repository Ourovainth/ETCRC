def _layers(cache):
    from transformers.cache_utils import DynamicCache, DynamicLayer
    if type(cache) is not DynamicCache or getattr(cache, 'offloading', False):
        raise TypeError('Only non-offloaded DynamicCache is supported')
    if not cache.layers or any(type(layer) is not DynamicLayer or not getattr(layer, 'is_initialized', getattr(layer, 'keys', None) is not None)
                               for layer in cache.layers):
        raise TypeError('Need initialized full-attention DynamicLayer entries')
    lengths = set()
    for layer in cache.layers:
        if (layer.keys.ndim != 4 or layer.keys.shape != layer.values.shape
                or layer.keys.dtype != layer.values.dtype):
            raise ValueError('Invalid full-attention K/V tensors')
        lengths.add(layer.keys.shape[-2])
    if len(lengths) != 1:
        raise ValueError('Inconsistent cache lengths')
    return cache.layers

def export_dynamic_cache(cache):
    """Tensor-only CPU archive, readable by torch.load(weights_only=True)."""
    return {'format': 'etcrc-full-dynamic-cache-v1', 'layers': [
        {'keys': layer.keys.detach().to('cpu', copy=True),
         'values': layer.values.detach().to('cpu', copy=True)} for layer in _layers(cache)]}

def restore_dynamic_cache(state, device='cpu'):
    from transformers.cache_utils import DynamicCache
    if state.get('format') != 'etcrc-full-dynamic-cache-v1' or not state.get('layers'):
        raise ValueError('Unsupported cache archive')
    legacy = tuple((row['keys'].to(device, copy=True), row['values'].to(device, copy=True))
                   for row in state['layers'])
    cache = DynamicCache.from_legacy_cache(legacy)
    _layers(cache)
    return cache
