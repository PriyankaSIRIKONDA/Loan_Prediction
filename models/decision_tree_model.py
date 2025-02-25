import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging
import joblib
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier



logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'  
)
logger = logging.getLogger(__name__)

class LoanPredictionModel:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=50,
            random_state=42,
            max_depth=3,
            min_samples_split=100,
            min_samples_leaf=50,
            class_weight='balanced',
            n_jobs=-1
        )
        self.label_encoders = {}
        self.features = [
            'Gender', 'Married', 'Dependents', 'Education', 
            'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome',
            'LoanAmount', 'Loan_Amount_Term', 'Property_Area'
        ]
        self.target = 'Loan_Status'
    
    def load_and_combine_data(self, good_data_path):
       
        try:
            all_files = [f for f in os.listdir(good_data_path) if f.endswith('_good.csv')]
            if not all_files:
                raise Exception("No good data files found for training")
            
            df_list = []
            for file in all_files:
                file_path = os.path.join(good_data_path, file)
                df = pd.read_csv(file_path)
                df_list.append(df)
            
            combined_df = pd.concat(df_list, ignore_index=True)
            logger.info(f"Combined {len(all_files)} files, total rows: {len(combined_df)}")
            
            return combined_df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def preprocess_data(self, df):
        try:
            processed_df = df.copy()
            
           
            categorical_columns = ['Gender', 'Married', 'Dependents', 'Education', 
                                 'Self_Employed', 'Property_Area']
            numerical_columns = ['ApplicantIncome', 'CoapplicantIncome',
                               'LoanAmount', 'Loan_Amount_Term']
            
           
            for column in categorical_columns:
                processed_df[column] = processed_df[column].astype(str)
                self.label_encoders[column] = LabelEncoder()
                processed_df[column] = self.label_encoders[column].fit_transform(processed_df[column])
            
          
            for column in numerical_columns:
                processed_df[column] = pd.to_numeric(processed_df[column], errors='coerce')
                median_value = processed_df[column].median()
                processed_df[column].fillna(median_value, inplace=True)
            
           
            processed_df[self.target] = processed_df[self.target].astype(str)
            self.label_encoders['target'] = LabelEncoder()
            processed_df[self.target] = self.label_encoders['target'].fit_transform(processed_df[self.target])
            
            return processed_df
            
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}")
            raise
    
    def train_model(self, good_data_path):
        try:
            with tqdm(desc="Training Progress", total=5) as pbar:
                df = self.load_and_combine_data(good_data_path)
                
             
                duplicates = df.duplicated().sum()
                logger.info(f"Number of duplicate rows: {duplicates}")
                
             
                df = df.drop_duplicates()
                
              
                logger.info("\nTarget variable distribution:")
                logger.info(df[self.target].value_counts(normalize=True))
                
              
                logger.info(f"Available columns: {df.columns.tolist()}")
             
                self.features = [f for f in self.features if f in df.columns]
                pbar.update(1)
                
                processed_df = self.preprocess_data(df)
                pbar.update(1)
                
                X = processed_df[self.features]
                y = processed_df[self.target]
                
             
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                cv_scores = []
                
             
                for fold, (train_idx, test_idx) in enumerate(tqdm(kf.split(X), desc="Cross-validation", total=5)):
                    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                    
                    self.model.fit(X_train, y_train)
                    score = self.model.score(X_test, y_test)
                    cv_scores.append(score)
                    logger.info(f"Fold {fold + 1} Score: {score:.4f}")
                
                pbar.update(1)
                
              
                self.model.fit(X, y)  
                y_pred = self.model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                pbar.update(1)

           
            logger.info("\nCross-validation Results:")
            logger.info(f"Mean CV Score: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")
            logger.info("\nFinal Model Performance:")
            logger.info(f"Accuracy: {accuracy:.4f}")
            logger.info("\nClassification Report:")
            logger.info(classification_report(y_test, y_pred))
            
            plt.figure(figsize=(8, 6))
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.savefig(os.path.join(os.path.dirname(good_data_path), 'confusion_matrix.png'))
            plt.close()
            
          
            plt.figure(figsize=(20,10))
            plot_tree(self.model.estimators_[0], 
                     feature_names=self.features, 
                     class_names=self.label_encoders['target'].classes_,
                     filled=True, 
                     rounded=True)
            plt.savefig(os.path.join(os.path.dirname(good_data_path), 'sample_tree.png'))
            plt.close()
            
           
            plt.figure(figsize=(10,6))
            feature_importance = pd.DataFrame({
                'feature': self.features,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            sns.barplot(x='importance', y='feature', data=feature_importance)
            plt.title('Feature Importance')
            plt.savefig(os.path.join(os.path.dirname(good_data_path), 'feature_importance.png'))
            plt.close()
            
            logger.info("\nFeature Importance:")
            logger.info(feature_importance)
            
            return accuracy
            
        except Exception as e:
            logger.error(f"Error in training: {str(e)}")
            raise
    
    def save_model(self, model_path):
        
        try:
            if not os.path.exists(model_path):
                os.makedirs(model_path)
            
            model_file = os.path.join(model_path, 'loan_model.joblib')
            encoders_file = os.path.join(model_path, 'encoders.joblib')
            
            joblib.dump(self.model, model_file)
            joblib.dump(self.label_encoders, encoders_file)
            
            logger.info(f"Model and encoders saved to {model_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

if __name__ == "__main__":
    
    BASE_PATH = "C:/Users/Acer/Desktop/loan_pred_dataset" 
    GOOD_DATA_PATH = os.path.join(BASE_PATH, "good_data")
    MODEL_PATH = os.path.join(BASE_PATH, "models")
    
   
    logger.info("Starting model training...")
    model = LoanPredictionModel()
    accuracy = model.train_model(GOOD_DATA_PATH)
  
    logger.info("Saving model...")
    model.save_model(MODEL_PATH)
    
    logger.info("Training completed!") 