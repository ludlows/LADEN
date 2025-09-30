# used to do prediction
import logging
import logging.config
import os 
import numpy as np
import sys 
from conf import LOGGING_CONFIG
import torch
from model.moe import MoE, __FEAT_DIM__, __CLS_DIM__
from embedding import load_csv_to_vec_list 
logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("my_logger")

def load_moe1():
    model = MoE(__FEAT_DIM__, 128, __CLS_DIM__, 5)
    model.load_state_dict(torch.load('./weights/moe1.pth'))
    logger.info("MOE-1 loaded : params number: " + str( sum(p.numel() for p in model.parameters())))
    model.eval()
    return model 

def load_moe2():
    model = MoE(__FEAT_DIM__, 64, 3, 3)
    model.load_state_dict(torch.load('./weights/moe2.pth'))
    logger.info("MOE-2 loaded : params number: " + str( sum(p.numel() for p in model.parameters())))
    model.eval()
    return model 

def inference(moe1, moe2, csv_path, K=0.09):
    """
    infer the class label from the csv file.
    Returns:
        pred_label_list: a list of labels. each label ranges from 0 to 3
    """
    vec_list = load_csv_to_vec_list(csv_path)
    logger.info(f"total {len(row_list)} rows in {csv_path}")
    pred_label_list = []
    with torch.no_grad():
        for vec in vec_list:
            X = np.expand_dims(vec, axis=0)
            X_tensor = torch.tensor(X, dtype=torch.float32)
            moe1_out = moe1(X_tensor)
            moe2_out = moe2(X_tensor)
            _, test_preds_moe1 = torch.max(moe1_out.data, 1)
            _, test_preds_moe2 = torch.max(moe2_out.data, 1)
            label_moe1 = test_preds_moe1.cpu().numpy()[i];
            if label_moe1 == 1:
                pred_label_list.append(1)
                continue
            label_moe2 = test_preds_moe2.cpu().numpy()[i];
            probs64 = torch.softmax(moe2_out, dim=1).numpy()[i]
            if label_moe2 == 0:
                pred_label_list.append(0)
            elif probs64[1] > probs64[2] and  probs64[1] - probs64[2] > K: 
                pred_label_list.append(2)
            else:
                pred_label_list.append(3)
    return pred_label_list

if __name__ == "__main__":
    moe1 = load_moe1()
    moe2 = load_moe2()
    csv_path = sys.argv[1]
    pred_label_list = inference(moe1, moe2, csv_path)
    for label in pred_label_list:
        print(label)