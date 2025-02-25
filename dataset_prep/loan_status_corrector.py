import pandas as pd
import numpy as np
import logging
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LoanStatusCorrector:
    def __init__(self, original_data_path):
        
        self.original_data = pd.read_csv(original_data_path)
        self.patterns = self.extract_patterns()
        
    def extract_patterns(self):
        """Extract loan approval patterns from original dataset"""
        try:
            patterns = {
                
                'overall_rate': (self.original_data['Loan_Status'] == 'Y').mean(),
                
                
                'education_rates': self.original_data.groupby('Education')['Loan_Status'].apply(
                    lambda x: (x == 'Y').mean()).to_dict(),
                'property_rates': self.original_data.groupby('Property_Area')['Loan_Status'].apply(
                    lambda x: (x == 'Y').mean()).to_dict(),
                'married_rates': self.original_data.groupby('Married')['Loan_Status'].apply(
                    lambda x: (x == 'Y').mean()).to_dict(),
                'credit_history_rates': self.original_data.groupby('Credit_History')['Loan_Status'].apply(
                    lambda x: (x == 'Y').mean()).to_dict(),
                
                
                'income_patterns': {
                    'min': self.original_data[self.original_data['Loan_Status'] == 'Y']['ApplicantIncome'].quantile(0.1),
                    'median': self.original_data[self.original_data['Loan_Status'] == 'Y']['ApplicantIncome'].median(),
                    'max': self.original_data[self.original_data['Loan_Status'] == 'Y']['ApplicantIncome'].quantile(0.9)
                },
                
                
                'loan_patterns': {
                    'min': self.original_data[self.original_data['Loan_Status'] == 'Y']['LoanAmount'].quantile(0.1),
                    'median': self.original_data[self.original_data['Loan_Status'] == 'Y']['LoanAmount'].median(),
                    'max': self.original_data[self.original_data['Loan_Status'] == 'Y']['LoanAmount'].quantile(0.9)
                }
            }
            
            
            logger.info("\nExtracted Approval Patterns:")
            logger.info(f"Overall approval rate: {patterns['overall_rate']:.2%}")
            
            for category, rates in patterns.items():
                if category.endswith('_rates'):
                    logger.info(f"\n{category.replace('_rates', '')} approval rates:")
                    for key, value in rates.items():
                        logger.info(f"{key}: {value:.2%}")
            
            return patterns
            
        except Exception as e:
            logger.error(f"Error extracting patterns: {str(e)}")
            raise
    
    def should_approve_loan(self, row):
        """Determine if a loan should be approved based on original patterns"""
        try:
            approval_score = 0
            
            
            if row['Credit_History'] == 1:
                approval_score += 3
            
            
            if row['ApplicantIncome'] >= self.patterns['income_patterns']['median']:
                approval_score += 2
            elif row['ApplicantIncome'] >= self.patterns['income_patterns']['min']:
                approval_score += 1
            
            
            if row['LoanAmount'] <= self.patterns['loan_patterns']['median']:
                approval_score += 2
            elif row['LoanAmount'] <= self.patterns['loan_patterns']['max']:
                approval_score += 1
            
            
            if row['Education'] in self.patterns['education_rates']:
                if self.patterns['education_rates'][row['Education']] > self.patterns['overall_rate']:
                    approval_score += 1
            
            
            if row['Property_Area'] in self.patterns['property_rates']:
                if self.patterns['property_rates'][row['Property_Area']] > self.patterns['overall_rate']:
                    approval_score += 1
            
            
            return approval_score >= 5
            
        except Exception as e:
            logger.error(f"Error in loan approval calculation: {str(e)}")
            return False
    
    def correct_loan_status(self, expanded_data_path, output_path):
        """Correct loan status in expanded dataset"""
        try:
            
            logger.info(f"Reading expanded dataset from {expanded_data_path}")
            expanded_df = pd.read_csv(expanded_data_path)
            original_status = expanded_df['Loan_Status'].copy()
            
            
            logger.info("Applying loan status corrections...")
            expanded_df['Loan_Status'] = expanded_df.apply(
                lambda row: 'Y' if self.should_approve_loan(row) else 'N', axis=1
            )
            
            
            changes = sum(original_status != expanded_df['Loan_Status'])
            new_approval_rate = (expanded_df['Loan_Status'] == 'Y').mean()
            
            logger.info("\nCorrection Statistics:")
            logger.info(f"Total records processed: {len(expanded_df)}")
            logger.info(f"Records corrected: {changes}")
            logger.info(f"Original approval rate: {self.patterns['overall_rate']:.2%}")
            logger.info(f"New approval rate: {new_approval_rate:.2%}")
            
            
            expanded_df.to_csv(output_path, index=False)
            logger.info(f"\nCorrected dataset saved to: {output_path}")
            
            return expanded_df
            
        except Exception as e:
            logger.error(f"Error correcting loan status: {str(e)}")
            raise

if __name__ == "__main__":
    
    BASE_PATH = "../"
    ORIGINAL_DATA = os.path.join(BASE_PATH, "loan_data_1.csv")
    EXPANDED_DATA = os.path.join(BASE_PATH, "loan_data_expanded.csv")
    OUTPUT_DATA = os.path.join(BASE_PATH, "loan_data_expanded_corrected.csv")
    
    
    logger.info("Initializing Loan Status Corrector...")
    corrector = LoanStatusCorrector(ORIGINAL_DATA)
    
   
    logger.info("Starting loan status correction...")
    corrected_df = corrector.correct_loan_status(EXPANDED_DATA, OUTPUT_DATA)
    logger.info("Loan status correction completed!") 