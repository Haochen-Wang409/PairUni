import numpy as np
import re
from rapidfuzz import fuzz
import numbers
import difflib


def extract_answers(preds):
    answers = []
    
    for pred in preds:
        answers.append(pred.strip().rstrip('.').lower())
    
    return answers

def get_score(pred, gt):
    try:
        if isinstance(gt, numbers.Number) and isinstance(pred, str):
            # 尝试将字符串转为数值
            if '.' in pred:
                pred = float(pred)
            else:
                pred = int(pred)
        elif isinstance(gt, str) and isinstance(pred, numbers.Number):
            pred = str(pred)
    except (ValueError, TypeError):
        pass  # 转换失败，保持原类型

    # 情况1：都是数值
    if isinstance(gt, numbers.Number) and isinstance(pred, numbers.Number):
        if gt == pred:
            return 1.0
        if gt == 0:
            # 避免除零，用绝对误差衡量
            return max(0.0, 1.0 - abs(pred) / (1 + abs(pred)))
        rel_error = abs(gt - pred) / abs(gt)
        return max(0.0, 1.0 - rel_error)
    # 情况2：都是字符串
    elif isinstance(gt, str) and isinstance(pred, str):
        # 使用 SequenceMatcher 计算相似度
        score = difflib.SequenceMatcher(None, str(gt).strip().lower(), 
                                         str(pred).strip().lower()).ratio()
        return score

    # 情况3：类型不同，尝试字符串化后模糊匹配
    else:
        str_gt = str(gt).strip().lower()
        str_pred = str(pred).strip().lower()
        # 防止过长或无意义字符串
        if len(str_gt) == 0 or len(str_pred) == 0:
            return 1.0 if str_gt == str_pred else 0.0
        score = difflib.SequenceMatcher(None, str_gt, str_pred).ratio()
        return score
    

class UnderstandReward:
    def __init__(self):
         pass

    @property
    def __name__(self):
        return 'UnderstandReward'

    def __call__(self, preds, gts, **kwargs):
        extract_preds = extract_answers(preds)
        rewards = []
        for pred, gt in zip(extract_preds, gts):
            score = get_score(pred, gt.lower())
            rewards.append(score)

        return rewards
