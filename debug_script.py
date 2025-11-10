import sys
print("Python path:", sys.path)

try:
    from baselines.gnn_utils import GCN
    print("Successfully imported GCN from baselines.gnn_utils")
except Exception as e:
    print("Error importing GCN:", str(e))

try:
    from syn_real.syn_command1 import BUDDY
    print("Successfully imported BUDDY from syn_real.syn_command1")
except Exception as e:
    print("Error importing BUDDY:", str(e))

try:
    from model import CNLinkPredictor, predictor_dict, convdict
    print("Successfully imported CNLinkPredictor, predictor_dict, and convdict from model")
except Exception as e:
    print("Error importing from model:", str(e))

try:
    from utils import PermIterator
    print("Successfully imported PermIterator from utils")
except Exception as e:
    print("Error importing PermIterator:", str(e)) 