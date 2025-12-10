from typing import Dict, Callable, List, Tuple

def estimate_elbo(
    simulate: Callable[[Dict[str, float], int], List[Tuple[Dict[str, float], float, float]]],
    guide_params: Dict[str, float],
    K: int = 100
) -> float:
    """
    Computes ELBO = E_q [ log p - log q ]
    Using the 'sim' output (trace, log_p, log_q) directly.
    """
    results = simulate(guide_params, K)
    # results is list of (trace, log_p, log_q)
    
    elbo_sum = 0.0
    for _, log_p, log_q in results:
        elbo_sum += (log_p - log_q)
        
    return elbo_sum / K

