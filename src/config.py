BASE_FEATURES = ['net_leverage', 
                 'cap_intensity',  
                 'log_rev', 
                 'ebitdamargin', 
                 'rev_growth',
                 'evebitda']

PRES_FEATURES = ['ticker', 
                 'net_leverage', 
                 'cap_intensity', 
                 'log_rev', 
                 'ebitdamargin', 
                 'rev_growth', 
                 'evebitda']

TARGET = "evebitda"
MIN_SECTOR_SAMPLES = 2
N_COMPS_DEFAULT = 5
RANDOM_STATE = 42