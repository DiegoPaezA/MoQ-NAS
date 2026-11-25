"""Catalog batch C004 (surrogate plan v2, §2.2): 200 NEW canonical NSS-v1a architectures, the test set of the F2 surrogate.
Label-free. The rule is that of C001 / C003 (``c003.build_c003``) with its own seed; C000, C001, C002, C003 and P012 are
excluded, only partition role S is eligible, and every record has the surrogate role ``test``."""
from . import c003

SEED = 2035
N_NEW = 200
BATCH = "C004"
RULE = "stratified_cells_v1 (as C001) + exclusion of C000/C001/C002/C003/P012 + partition role S"
ROLE_SALT = "nss-surrogate-test-c004-v1:"
ROLE_SIZES = {"test": 200}


def build_c004(excluded_ids, space=None, ref=None):
    return c003.build_c003(excluded_ids, space, seed=SEED, n_new=N_NEW, ref=ref, batch=BATCH, rule=RULE,
                           role_sizes=ROLE_SIZES, role_salt=ROLE_SALT)
