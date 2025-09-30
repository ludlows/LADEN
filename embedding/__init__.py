import requests
import numpy as np 
import re
import csv
import logging
import logging.config
import json 
import sys
import os


from conf import LOGGING_CONFIG
from database import DBHandler
# LOG configuration
logging.config.dictConfig(LOGGING_CONFIG)

# get logger
logger = logging.getLogger("my_logger")

logger.info('use the settings inside conf folder')

__slots__= ["to_numpy", "load_csv_to_db", "load_csv_to_row_list", "load_csv_to_vec_list"]

# self hotst LLM server for OPENAI API compatible.
__URL__ = "http://127.0.0.1:1234/v1/embeddings"

def to_numpy(text):
    """
    use openai api to convert text to numpy array at sementical level.
    """
    data = {'input': text}
    json_str = json.dumps(data, ensure_ascii=False, indent=2)
    
    headers = {
        'Content-Type': 'application/json'
    }
    response = requests.post(__URL__, data=json_str, headers=headers, timeout=(120, 240))
    if response.status_code == 200:
        result = response.json()
        embedding = result['data'][0]['embedding']
        return np.array(embedding)
    elif response.status_code == 400:
        try:
            error_detail = response.json()
            logger.error("input json data = %s", json_str)
            logging.error(f"Bad Request. Error details: {error_detail}")
        except ValueError:
            logger.error(f"error input info: {json_str}")
            logger.error("Bad Request. Server returned non - JSON error response.")
    else:
        logger.error("Request failed with status code {response.status_code}")
    # print(data)
    return None

def load_csv_to_vec_list(csv_path):
    """
    read csv line by line (skip header) and gets semantic vector from LLM service line by line (for inference).
    Returns:
        vec_list: a list of numpy array. each array is the semantic vector of the text.
    """
    vec_list = []
    with open(csv_path, 'r', encoding='utf-8') as file:
        reader = csv.reader(file)
        i  = 0
        for row in reader:
            if i == 0:
                i+=1
                continue # skip header
            row_id = int(row[0])
            user_id = int(row[1])
            text = row[3]
            text = text.strip('["')
            text = text.strip('"]')
            pattern = r'", "'
            text = re.sub(pattern, ' ', text)
            emb = None
            try:
                emb = to_numpy(text)
            except Exception as e:
                logger.error(f"row_id = {row_id}", e )
                continue;
            if emb is None:
                logger.error(f"row_id = {row_id} emb is None")
                continue
            vec_list.append(emb)
            i += 1
            if i % 10 == 0:
                logger.info("processed %d rows", i)
    assert(len(vec_list) == i - 1, "the number of vectors is wrong")
    return vec_list


def load_csv_to_row_list(csv_path):
    """
    load csv file to row list, only for training.
    """
    row_list = []
    with open(csv_path, 'r', encoding='utf-8') as file:
        reader = csv.reader(file)
        i  = 0
        for row in reader:
            if i == 0:
                i+=1
                continue # skip header
            row_id = int(row[0])
            user_id = int(row[1])
            # skip 
            text = row[3]
            # print(row_id)
            # print(row)
            label = int(row[4])
            # text processing
            text = text.strip('["')
            text = text.strip('"]')
            pattern = r'", "'
            text = re.sub(pattern, ' ', text)
            emb = None
            try:
                emb = to_numpy(text)
            except Exception as e:
                logger.error(f"row_id = {row_id}", e )
                continue;
            if emb is None:
                logger.error(f"row_id = {row_id} emb is None")
                continue
            row_list.append({
                "id": row_id,
                "user_id": user_id,
                "txt": text,
                "label": label,
                "embedding": emb.tolist(),
            })
            i += 1
            if i % 10 == 0:
                logger.info("processed %d rows", i)
    return row_list


def load_csv_to_db(csv_path, db_handler) :
    """
    load csv file to postgres database.
    Args:
        csv_path (str): csv file path.
        db_handler (PostgresHandler): postgres database handler.
    """
    if not db_handler.connect():
        logger.error("connect database failed")
        return
    with open(csv_path, 'r', encoding='utf-8') as file:
        reader = csv.reader(file)
        i  = 0
        for row in reader:
            if i == 0:
                i+=1 # skip header
                continue
            row_id = int(row[0])
            user_id = int(row[1])
            # skip 
            text = row[3]
            # print(row_id)
            # print(row)
            label = int(row[4])
            # text processing
            text = text.strip('["')
            text = text.strip('"]')
            pattern = r'", "'
            text = re.sub(pattern, ' ', text)
            emb = None
            try:
                emb = to_numpy(text)
            except Exception as e:
                logger.error(f"row_id = {row_id}", e )
            if emb is None:
                logger.error(f"row_id = {row_id} emb is None")
                continue; # keep going
            try:
                db_handler.insert_data("tb_train_txt", [
                    {
                        "id": row_id,
                        "user_id": user_id,
                        "txt": text,
                        "label": label,
                        "embedding": emb.tolist(),
                    }
                ])
            except Exception as e:
                logger.error(f"failed to load info at row_id = {row_id} into database", e)            
            i += 1
            if i % 10 == 0:
                logger.info("processed %d rows", i)

def load_csv_to_db_test_data(csv_path, db_handler) :
    """
    load csv file to postgres database.
    Args:
        csv_path (str): csv file path.
        db_handler (PostgresHandler): postgres database handler.
    """
    if not db_handler.connect():
        logger.error("connect database failed")
        return
    with open(csv_path, 'r', encoding='utf-8') as file:
        reader = csv.reader(file)
        i  = 0
        for row in reader:
            if i == 0:
                i+=1 # skip header
                continue
            row_id = int(row[0])
            user_id = int(row[1])
            # skip 
            text = row[3]
            # print(row_id)
            # print(row)
            # text processing
            text = text.strip('["')
            text = text.strip('"]')
            pattern = r'", "'
            text = re.sub(pattern, ' ', text)
            emb = None
            try:
                emb = to_numpy(text)
            except Exception as e:
                logger.error(f"row_id = {row_id}", e )
            if emb is None:
                logger.error(f"row_id = {row_id} emb is None")
                continue; # keep going
            try:
                db_handler.insert_data("tb_test_txt", [
                    {
                        "id": row_id,
                        "user_id": user_id,
                        "txt": text,
                        "embedding": emb.tolist(),
                    }
                ])
            except Exception as e:
                logger.error(f"failed to load info at row_id = {row_id} into database", e)            
            i += 1
            if i % 10 == 0:
                logger.info("processed %d rows", i)

def insert_data_to_db(db_handler, row_id, user_id, label, txt) : 
    """
    insert data into postgres database.
    Args:
        db_handler (PostgresHandler): postgres database handler.
        row_id (int): row id.
        user_id (int): user id.
        label (int): label.
        txt (str): text.
    """
    emb = to_numpy(txt)
    if emb is None:
        logger.error(f"row_id = {row_id} emb is None")
        return
    try:
        db_handler.insert_data("tb_train_txt", [
            {
                "id": row_id,
                "user_id": user_id,
                "txt": txt,
                "label": label,
                "embedding": emb.tolist(),
            }
        ])
    except Exception as e:
        logger.error(f"failed to load info at row_id = {row_id} into database", e)            


# if __name__ == "__main__":
    #print(to_numpy("hello world1111"))
    # used 10 seconds per row to get embedding vector, not a good computer
    # rows = load_csv_to_row_list("C:\\Users\\lenovo\\Downloads\\train.csv")
    # print(len(rows))
    # print(rows[-1])
    # db_handler = DBHandler()
    # load_csv_to_db("C:\\Users\\lenovo\\Downloads\\train.csv", db_handler)
    # db_handler = DBHandler()
    # db_handler.connect()
    # load_csv_to_db_test_data("C:\\Users\\lenovo\\Downloads\\origin\\evaluate_on_leaderboard.csv", db_handler)  
    # db_handler.close()

