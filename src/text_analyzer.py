import re
import pandas as pd
from collections import Counter

class JobTextAnalyzer:
    def __init__(self):
        self.fake_indicators = [
            'immediate', 'urgent', 'work from home', 'earn money', 'quick money',
            'no experience', 'high salary', 'flexible hours', 'start immediately',
            'easy money', 'hiring now', 'apply now', 'limited time'
        ]
        
        self.real_indicators = [
            'experience required', 'degree', 'qualifications', 'team player',
            'competitive salary', 'benefits package', 'professional', 'skills',
            'responsibilities', 'minimum requirements'
        ]
    
    def clean_text(self, text):
        """Clean and preprocess text"""
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters
        return text
    
    def count_keywords(self, text, keywords):
        """Count how many scam indicators appear in text"""
        text = self.clean_text(text)
        count = 0
        for keyword in keywords:
            if keyword in text:
                count += 1
        return count
    
    def analyze_job_description(self, description):
        """Analyze a single job description for scam patterns"""
        if pd.isna(description):
            return {
                'fake_indicators_count': 0,
                'real_indicators_count': 0,
                'text_length': 0,
                'has_salary_promise': 0,
                'has_urgency': 0
            }
        
        clean_desc = self.clean_text(description)
        
        analysis = {
            'fake_indicators_count': self.count_keywords(clean_desc, self.fake_indicators),
            'real_indicators_count': self.count_keywords(clean_desc, self.real_indicators),
            'text_length': len(clean_desc.split()),
            'has_salary_promise': 1 if any(word in clean_desc for word in ['salary', 'earn', 'money', 'pay']) else 0,
            'has_urgency': 1 if any(word in clean_desc for word in ['immediate', 'urgent', 'now', 'quick']) else 0
        }
        
        return analysis