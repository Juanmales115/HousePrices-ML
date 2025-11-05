import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    1. Learn skewed (numerical) columns in fit().
    2. Create new characteristics to help the model.
    3. Handle missing values by imputation.
    4. Apply np.log1p() to columns with hig values of skew.
    Parameters: 
    skew_threshold: float, default=1.0
        minimum value of skew to start applying np.log1p(). 
    eps: float, default = 0.001
        Value to prevent divisions by 0. Default = 0.001
    """
    
    def __init__(self, skew_threshold=1.0, eps=0.001):
        self.skew_threshold = skew_threshold
        self.eps = eps

    def fit(self, X, y=None):
            #In lotfrontage column we are going to impute by the median value grouped by Neighborhood. 
            # We must learn this info here to prevent data leakage.
            self.lotfrontage_map_ = X.groupby('Neighborhood')['LotFrontage'].median()            
            numeric_features = X.select_dtypes(include=np.number) #Select numeric features
            
            # Some columns must not be transformed by np.log1p. So we save them to exclude (Dates, Sparse)
            cols_to_exclude_from_log = [
                'GarageYrBlt', 'YearBuilt', 'YearRemodAdd', 'YrSold', 'MoSold',
                'MSSubClass', 'PoolArea', 'MiscVal', '3SsnPorch', 'LowQualFinSF', 
                'BsmtFinSF2', 'ScreenPorch', 'EnclosedPorch', 
                'BsmtHalfBath', 'KitchenAbvGr' # Sparse Data
            ]
            
            #Calculate skew
            skewness_all = numeric_features.skew()
            #Save cols that have more skewed than the skew threshold
            skewed_cols_candidates_all = skewness_all[abs(skewness_all) > self.skew_threshold].index.tolist()
            #Exclude cols in which I must not apply log 
            self.skewed_cols_ = [col for col in skewed_cols_candidates_all if col not in cols_to_exclude_from_log]

            return self

    def transform(self, X, y=None):
        eps = self.eps
        #Copy the original dataframe so we avoid changing it
        X_t = X.copy()

        # MSSubClass into categorical
        X_t['MSSubClass'] = X_t['MSSubClass'].astype(str)        

        # Some columns with NaN values shows that the house lack of something. We can use this information
        # to create a new column and help the model to perform better.
        X_t['MSSubClass'] = X_t['MSSubClass'].astype(str)
        X_t['Has_Pool'] = X_t['PoolQC'].notna()
        X_t['Has_Alley'] = X_t['Alley'].notna()
        X_t['Has_Fence'] = X_t['Fence'].notna()
        X_t['Has_MasVnrType'] = X_t['MasVnrType'].notna()
        X_t['Has_FireplaceQu'] = X_t['FireplaceQu'].notna()
        X_t['Has_Garage'] = X_t['GarageQual'].notna()
        X_t['Has_Bsmt'] = X_t['BsmtExposure'].notna()

        # Impute
        X_t['LotFrontage'] = X_t.apply(
            lambda row: self.lotfrontage_map_[row['Neighborhood']] if pd.isna(row['LotFrontage']) else row['LotFrontage'],axis=1)
        
        # This column will be imputed with zero.
        num_cols_fill_zero = [
            'MasVnrArea', 'GarageYrBlt', 'BsmtFinSF1', 'BsmtFinSF2', 
            'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath',
            'GarageCars', 'GarageArea'
        ]
        for col in num_cols_fill_zero:
            if col in X_t.columns: # Be sure that the column exists
                X_t[col] = X_t[col].fillna(0)
            
        # Impute with a string 'None' in this categorical columns
        cat_cols_fill_none = [
            'MiscFeature', 'Alley', 'MasVnrType', 'GarageType', 
            'PoolQC', 'Fence', 'FireplaceQu', 'GarageQual',
            'GarageFinish', 'GarageCond', 'BsmtExposure', 'BsmtQual',
            'BsmtCond', 'BsmtFinType1', 'BsmtFinType2'
        ]
        for col in cat_cols_fill_none:
            if col in X_t.columns:
                X_t[col] = X_t[col].fillna('None')
    
       # New columns creation. 

        X_t['TotalSF'] = (X_t['BsmtFinSF1'] + 
                            X_t['BsmtFinSF2'] + 
                            X_t['1stFlrSF'] + 
                            X_t['2ndFlrSF']) # Total surface
        
        X_t['Low_Qual_SF_percent'] = (X_t['LowQualFinSF'])/(X_t['TotalSF']+eps) # Percentage of not finished surface
        
        X_t['TotalBath'] = (X_t['FullBath'] + 
                            0.5 * X_t['HalfBath'] + 
                            X_t['BsmtFullBath'] + 
                            0.5 * X_t['BsmtHalfBath']) # Number of baths
        
        X_t['Baths_per_Bedrooms'] = X_t['TotalBath']/(X_t['BedroomAbvGr']+eps)
        
        X_t['Age'] = X_t['YrSold'] - X_t['YearBuilt']
        X_t['RemodAge'] = X_t['YrSold'] - X_t['YearRemodAdd']
        X_t['IsRemod'] = (X_t['YearRemodAdd'] != X_t['YearBuilt']).astype(int) # House remodeled if Year built is not the same as YearRemodAdd
        
        X_t['MoSold_cos'] = np.cos(X_t['MoSold']) # Periodic variables
        X_t['MoSold_sin'] = np.sin(X_t['MoSold'])

        X_t['LotShape_LandContour'] = X_t['LotShape'] + '-' + X_t['LandContour']
        X_t['Land_Slope_Contour'] = X_t['LandSlope'] + '-' + X_t['LandContour']
        X_t['HouseStyle_in_Neighborhood'] = X_t['Neighborhood'] + '-' + X_t['HouseStyle']
        X_t['Conditions'] = X_t['Condition1'] + '-' + X_t['Condition2']
        X_t['roof_style_mat'] = X_t['RoofStyle'] + '-' + X_t['RoofMatl']
        X_t['Exterior'] = X_t['Exterior1st'] + '-' + X_t['Exterior2nd']
        X_t['Exterior_Qual1'] = X_t['Exterior1st'] + '-'+ X_t['ExterQual']
        X_t['Exterior_Qual2'] = X_t['Exterior2nd'] + '-'+ X_t['ExterQual']
        X_t['Exterior_Qual_total'] = X_t['Exterior'] + '-'+ X_t['ExterQual']
        X_t['Exterior_Cond1'] = X_t['Exterior1st'] + '-'+ X_t['ExterCond']
        X_t['Exterior_Cond2'] = X_t['Exterior2nd'] + '-'+ X_t['ExterCond']
        X_t['Exterior_Cond_total'] = X_t['Exterior'] + '-'+ X_t['ExterCond']
        X_t['Quality'] = X_t['OverallQual'] + X_t['OverallCond']
        X_t['Bsm_Qual_Cond'] = X_t['BsmtQual'] + '-' + X_t['BsmtCond']
        X_t['Bsm_Expo_Cond'] = X_t['BsmtCond'] + '-' + X_t['BsmtExposure']
        X_t['BsmtFin'] = X_t['BsmtFinType1'] + '-' + X_t['BsmtFinType2']
        X_t['BsmtSF_div_BsmtUnfSF'] = (X_t['BsmtFinSF1'] + X_t['BsmtFinSF2'])/(X_t['BsmtUnfSF']+eps)
        X_t['Heating_and_Qual'] = X_t['Heating'] + '-' + X_t['HeatingQC']
        X_t['Heating_and_CentralAir'] = X_t['Heating'] + '-' + X_t['CentralAir'].astype(str)

        X_t['Bedrooms_percentage_above_grade'] = X_t['BedroomAbvGr']/(X_t['TotRmsAbvGrd']+eps)
        X_t['Baths_percentage_above_grade'] = (X_t['FullBath'] + 0.5 * X_t['HalfBath'])/(X_t['TotRmsAbvGrd']+eps)
        X_t['FirePlaces_with_Qual'] = X_t['Fireplaces'].astype(str) + '-' + X_t['FireplaceQu']

        X_t['Garage_Type_Qual'] = X_t['GarageType'] + '-' + X_t['GarageQual']
        X_t['Garage_Type_Cond'] = X_t['GarageType'] + '-' + X_t['GarageCond']
        X_t['Garage_QualCon'] = X_t['GarageQual'] + '-' + X_t['GarageCond']
        X_t['Garage_Cars_per_Area'] = X_t['GarageCars']/(X_t['GarageArea']+eps)
        X_t['Garage_old_compare_to_house'] = X_t['YearBuilt'] - X_t['GarageYrBlt']
        X_t['Garage_type_paved'] = X_t['GarageType'] + '-' + X_t['PavedDrive']

        X_t['Porch_SF'] = X_t['OpenPorchSF'] + X_t['EnclosedPorch'] + X_t['3SsnPorch'] + X_t['ScreenPorch']

        X_t['Sale_Type_Cond'] = X_t['SaleType'] + X_t['SaleCondition']

        
       
        # Final Step: Apply np.log1 to skewed variables.
        cols_to_transform = [col for col in self.skewed_cols_ if col in X_t.columns]
        X_t[cols_to_transform] = np.log1p(X_t[cols_to_transform])
            
        return X_t
    
class TargetEncoderWithSmoothing(BaseEstimator, TransformerMixin):
    """
    Apply target Encoding (With smoothing)
    Parameters: 
    -----------
    cols : list
        list of columns to Target Encode
    target_col_name : str, Default = SalePrice
        Name of target column
    smoothing : float, default=5.0
        Smoothing factor (m). Higher values give more weight to the overall average.        
    """
    def __init__(self, cols, target_col_name='SalePrice', smoothing=5.0):
        self.cols = cols
        self.target_col_name = target_col_name
        self.smoothing = smoothing
        self.means_ = {}
        self.global_mean_ = 0

    def fit(self, X, y=None):
        X_fit = X.copy()
        X_fit[self.target_col_name] = y
        
        # Calculate global mean
        self.global_mean_ = X_fit[self.target_col_name].mean()
        
        for col in self.cols:
            # Calculate mean grouped by categories
            agg = X_fit.groupby(col)[self.target_col_name].agg(['count', 'mean'])
            counts = agg['count']
            means = agg['mean']
            # Calculate smoothed mean
            smoothed_means = (means * counts + self.global_mean_ * self.smoothing) / (counts + self.smoothing)
            # Save means
            self.means_[col] = smoothed_means.to_dict()
            
        return self

    def transform(self, X, y=None):
        X_trans = X.copy()
        for col in self.cols:
            # Create the name of the encoded column
            encoded_col_name = f'{col}_TargetEncoded'
            # Map means
            X_trans[encoded_col_name] = X_trans[col].map(self.means_[col]).fillna(self.global_mean_)
            # Drop original column
            X_trans = X_trans.drop(col, axis=1)
        return X_trans

    # Needed for pipeline compatibility
    def get_feature_names_out(self, input_features=None):
        output_features = list(input_features)
        for col in self.cols:
            # Add encoded name
            output_features.append(f'{col}_TargetEncoded')
            # Drop original column 
            if col in output_features:
                output_features.remove(col)
        return output_features
    
class SF_Area_Adjust(BaseEstimator, TransformerMixin): # Thought to be used after ordinal encoding
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        X_t = X.copy()
        
        X_t['Adjusted_PoolArea'] = X_t['ord__PoolQC'] * X_t['remainder__PoolArea']
        X_t['Adjusted_GarageArea'] = X_t['ord__GarageQual'] * X_t['remainder__GarageArea']
        
        X_t['Adjusted_Bsmt_FinishedSF'] = (X_t['ord__BsmtFinType1'] + X_t['ord__BsmtFinType2']) * X_t['remainder__TotalBsmtSF']
        X_t['Adjusted_BsmtSF'] = X_t['remainder__TotalBsmtSF'] * (X_t['ord__BsmtQual'] + X_t['ord__BsmtCond']) / 2
        
        X_t['Adjusted_MasVnrArea'] = (X_t['ord__ExterQual'] + X_t['ord__ExterCond']) * X_t['remainder__MasVnrArea'] / 2
    
        X_t['Adjusted_TotalSF'] = X_t['remainder__TotalSF'] * (X_t['remainder__OverallQual'] + X_t['remainder__OverallCond']) / 5

        return X_t