import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing

FEATURES=['household_members','air_conditioners','refrigerators','electric_fans','lights','televisions','appliance_count','estimated_baseline_daily_kwh','billing_days','month','previous_month_kwh']
def prepare(b):
    b=b.copy(); b['billing_month']=pd.to_datetime(b.billing_month).dt.to_period('M').dt.to_timestamp(); b=b.sort_values(['household_id','billing_month']); b['month']=b.billing_month.dt.month
    # Recompute lag; do not treat gaps as consecutive months.
    g=b.groupby('household_id'); lag=g.consumption_kwh.shift(); prev=g.billing_month.shift(); b['previous_month_kwh']=lag.where(prev==b.billing_month-pd.offsets.MonthBegin(1))
    return b

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); valid=y!=0
    return {'MAE (kWh)':mean_absolute_error(y,p),'RMSE (kWh)':np.sqrt(mean_squared_error(y,p)),'R²':r2_score(y,p) if len(y)>1 and np.var(y)>0 else np.nan,'MAPE (%)':np.mean(np.abs((y[valid]-p[valid])/y[valid]))*100 if valid.any() else np.nan}

def regression(b):
    d=prepare(b).dropna(subset=FEATURES+['consumption_kwh']); months=sorted(d.billing_month.unique()); cut=months[max(1,int(len(months)*.67))]; train=d[d.billing_month<cut]; test=d[d.billing_month>=cut].copy()
    if len(train)<20 or len(test)<2: raise ValueError('Insufficient chronological training/test data.')
    model=RandomForestRegressor(n_estimators=120,min_samples_leaf=3,random_state=42,n_jobs=-1); model.fit(train[FEATURES],train.consumption_kwh); test['predicted_kwh']=model.predict(test[FEATURES]); return model,test,metrics(test.consumption_kwh,test.predicted_kwh),metrics(test.consumption_kwh,test.previous_month_kwh),str(pd.Timestamp(cut).date())

def forecast(b,horizon=3):
    d=prepare(b); s=d.groupby('billing_month').consumption_kwh.mean().asfreq('MS');
    if len(s)<12 or s.isna().any(): raise ValueError('Forecast needs at least 12 consecutive monthly observations.')
    n=max(3,len(s)//4); train=s.iloc[:-n]; test=s.iloc[-n:]; fit=lambda x: ExponentialSmoothing(x,trend='add',damped_trend=True,initialization_method='estimated').fit(); pred=fit(train).forecast(n).clip(lower=0); future=fit(s).forecast(horizon).clip(lower=0); return s,pred,future,metrics(test,pred),metrics(test,np.repeat(train.iloc[-1],n))
