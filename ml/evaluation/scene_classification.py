"""Scene-level three-class metrics; labels 0=clean, 1=oil, 2=lookalike."""
import numpy as np
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, average_precision_score

def scene_classification_metrics(labels, probabilities):
    labels=np.asarray(labels); probabilities=np.asarray(probabilities)
    return {'confusion_matrix':confusion_matrix(labels,probabilities.argmax(1),labels=[0,1,2]).tolist(),
            'balanced_accuracy':float(balanced_accuracy_score(labels,probabilities.argmax(1))),
            'oil_average_precision':float(average_precision_score(labels==1,probabilities[:,1]))}
