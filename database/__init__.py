import psycopg2
from psycopg2 import OperationalError
import logging
from conf import LOGGING_CONFIG
from conf import DB_CONFIG
# LOG configuration
logging.config.dictConfig(LOGGING_CONFIG)

# get LOGGER
logger = logging.getLogger("my_logger")

class DBHandler:
    """
    PostgreSQL interface 
    """
    def __init__(self, db_name=DB_CONFIG['database'], user=DB_CONFIG['user'], password=DB_CONFIG['password'], host=DB_CONFIG['host'], port=DB_CONFIG['port']):
        """
        initialize the database connection
        Args:
            db_name (str): database name
            user (str): username
            password (str): password
            host (str, optional): database server IP, 127.0.0.1 as the default
            port (str, optional): database server PORT, 5432 as the default
        """
        self.db_name = db_name
        self.user = user
        self.password = password
        self.host = host
        self.port = port
        self.connection = None
    
    def connect(self):
        """
        connect to the database
        Returns:
            bool: True if connection is successful, False otherwise
        """
        try:
            self.connection = psycopg2.connect(
                dbname=self.db_name,
                user=self.user,
                password=self.password,
                host=self.host,
                port=self.port
            )
            logger.info(f"successfully connect to database: {self.db_name}")
            return True
        except OperationalError as e:
            logger.error(f"connect to database failed: {e}")
            return False
    
    def insert_data(self, table_name, data):
        """
        insert data to the table
        Args:
            table_name (str): table name
            data (list of dict): data to insert, each dict represents a row
        Returns:
            bool: True if insert is successful, False otherwise
        """
        if not self.connection:
            logger.error("not connected to database, failed to insert data")
            return False
        if not data:
            logger.warning("no data to insert")
            return True
        try:
            cursor = self.connection.cursor()
            # fetch column names
            columns = list(data[0].keys())
            columns_str = ", ".join(columns)
            placeholders = ", ".join(["%s"] * len(columns))
            # build INSERT statement
            insert_query = f"INSERT INTO {table_name} ({columns_str}) VALUES ({placeholders});"
            # prepare data
            values = [tuple(item[col] for col in columns) for item in data]
            # execute batch insert
            cursor.executemany(insert_query, values)
            self.connection.commit()
            logger.info(f"successfully insert {len(data)} rows of data to table: {table_name}")
            return True
        except Exception as e:
            logger.error(f"insert data failed: {e}")
            self.connection.rollback()
            return False
        finally:
            if 'cursor' in locals():
                cursor.close()
    
    def query_data(self, query, params=None):
        """
        execute query statement
        
        Args:
            query (str): SQL query statement
            params (tuple, optional): query parameters, default None
        
        Returns:
            list: query result list, each element is a dict; if query failed return None
        """
        if not self.connection:
            logger.error("not connected to database, failed to query data")
            return None
        
        try:
            cursor = self.connection.cursor()
            cursor.execute(query, params or ())
            
            # get column names
            columns = [desc[0] for desc in cursor.description]
            
            # convert query result to dict list
            result = []
            for row in cursor.fetchall():
                result.append(dict(zip(columns, row)))
            
            # logger.info(f"query success, return {len(result)} rows of data")
            return result
        except Exception as e:
            logger.error(f"query data failed: {e}")
            return None
        finally:
            if 'cursor' in locals():
                cursor.close()
    
    def close(self):
        """close database connection"""
        if self.connection:
            self.connection.close()
            logger.info("database connection closed")
