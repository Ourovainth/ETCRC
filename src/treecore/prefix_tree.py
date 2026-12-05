def choose(values,criterion):
    if criterion=='utility':key=lambda v:(-v['utility_units'],tuple(v['actions']))
    elif criterion=='correctness_then_length':key=lambda v:(-v['R'],v['L'],tuple(v['actions']))
    else:raise ValueError('Unknown objective')
    return min(values,key=key)
