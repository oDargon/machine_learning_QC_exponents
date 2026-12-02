# Prebuilt objectives for genano_opt. Each is f(E_contr, E_prim) -> float, minimised:
# E_contr / E_prim are {label: energy} on the contracted / primitive basis, labels as in INPUTS.


def contraction_loss(E_contr: dict, E_prim: dict) -> float:
    total = 0.0
    for k in E_contr:
        total += E_contr[k] - E_prim[k]
    return total


def ip_ea_deviation(neutral: str, cation: str | None = None, anion: str | None = None):
    # |IP_contr - IP_prim| + |EA_contr - EA_prim|, IP = E(cation) - E(neutral), EA = E(neutral) - E(anion):
    # how much the contraction distorts the IP and EA the inputs give on the primitive basis.
    # Arguments are the INPUTS labels; leave cation or anion out to use only the other.
    if cation is None and anion is None:
        raise ValueError("ip_ea_deviation: give a cation and/or an anion label")

    def f(E_contr: dict, E_prim: dict) -> float:
        total = 0.0
        if cation is not None:
            total += abs((E_contr[cation] - E_contr[neutral]) - (E_prim[cation] - E_prim[neutral]))
        if anion is not None:
            total += abs((E_contr[neutral] - E_contr[anion]) - (E_prim[neutral] - E_prim[anion]))
        return total

    f.__name__ = "ip_ea_deviation"
    return f


def loss_plus_ip_ea(neutral: str, cation: str | None = None, anion: str | None = None, lam: float = 10.0):
    # contraction_loss + lam * ip_ea_deviation. ip_ea_deviation alone is minimised by making the states'
    # losses cancel in the differences, at the cost of the total loss; this keeps the loss as the main term.
    # lam = 10 kept IP/EA at their equal-weight level for O and Mn, lam = 1 did not
    ipea = ip_ea_deviation(neutral, cation, anion)

    def f(E_contr: dict, E_prim: dict) -> float:
        return contraction_loss(E_contr, E_prim) + lam * ipea(E_contr, E_prim)

    f.__name__ = f"loss_plus_{lam:g}_ip_ea"
    return f
