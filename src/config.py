# Intrinsic features the model learns from. EV/EBITDA is the target only,
# never an input and never part of the peer-selection distance.
FEATURES = ['net_leverage',
            'cap_intensity',
            'log_rev',
            'ebitdamargin',
            'rev_growth']

TARGET = "evebitda"
MIN_SECTOR_SAMPLES = 10   # minimum firm-years needed to train a sector model
N_COMPS_DEFAULT = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42
