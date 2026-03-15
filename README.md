# LADEN: A LLM-AideD ENsemble Model for Suicide Risk Prediction
```
@inproceedings{wang2025laden,
  title={LADEN: A LLM-AideD ENsemble Model for Suicide Risk Prediction},
  author={Wang, Miao},
  booktitle={2025 IEEE International Conference on Big Data (BigData)},
  pages={8175--8180},
  year={2025},
  organization={IEEE},
  keywords={suicide risk;large language model;imbalanced classification;embedding vector;semantic information;mental health;vector database},
  doi={10.1109/BigData66926.2025.11400928}
}
```

## software requirements
    Python 3.11.9
    LM studio 0.3.22

## install python libraries
    pip install -r requirements.txt 

## install LM studio and Qwen3 Embedding 0.6B (Q8_0)
    1. download lm studio from https://lmstudio.ai/
    2. install lm studio
    3. open lm studio
    4. click on "install model"
    5. select "Qwen3 Embedding 0.6B (Q8_0)"
    6. click on "install"
    7. wait for the installation to finish

## setup LLM service using LM studio
![devmod.png](./img/devmod.png)
![choosemodel.png](./img/choosemodel.png)
1. click on "Developer"
2. enable "Status Running"
3. select a model to load, choose "Qwen3 Embedding 0.6B"

## run Python code to get predictions

```bash
python laden.py /your/path/to/evaluate_on_leaderboard.csv > predictions.csv
```

