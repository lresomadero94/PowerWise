from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from analytics import prepare,regression,forecast,FEATURES
st.set_page_config(page_title='PowerWise | Energy Intelligence',page_icon='⚡',layout='wide')
st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FA;
    }

    [data-testid="stSidebar"] {
        background-color: #162F46;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h2 {
        color: #FFFFFF;
    }

    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE5ED;
        border-left: 5px solid #168578;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 3px 8px #00000008;
    }

    [data-testid="stMetricValue"] {
        color: #168578;
        font-weight: 700;
    }

    h1, h2, h3 {
        color: #162F46;
    }

    .stPlotlyChart {
        background-color: #FFFFFF;
        padding: 15px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)
st.title('⚡ PowerWise | Household Energy Intelligence')
st.caption('Lawrence C. Resomadero • BSIS • Agusan del Sur State University • Proposed locale: Sta. Cruz, Rosario, Agusan del Sur')
BASE=Path(__file__).parent
@st.cache_data
def load(): return tuple(pd.read_csv(BASE/f) for f in ['households.csv','appliances.csv','monthly_bills.csv'])
h,a,b=load()
with st.sidebar:
    st.header('Data and filters')
    custom=st.checkbox('Use replacement CSV datasets')
    if custom:
        uploads=[st.file_uploader(f,type='csv',key=f) for f in ['households.csv','appliances.csv','monthly_bills.csv']]
        if not all(uploads): st.info('Upload all three files with the bundled schema.'); st.stop()
        try:
            new=[pd.read_csv(f) for f in uploads]
            for old,n in zip((h,a,b),new):
                if not set(old.columns)<=set(n.columns): raise ValueError('Missing required columns.')
            h,a,b=new
        except Exception as e: st.error(str(e)); st.stop()
try:
    b=prepare(b)
    if h.household_id.duplicated().any() or a.duplicated(['household_id','appliance_type']).any() or b.duplicated(['household_id','billing_month']).any(): raise ValueError('Duplicate keys found.')
    if not set(b.household_id)<=set(h.household_id) or not set(a.household_id)<=set(h.household_id): raise ValueError('Unmatched household IDs.')
    for c in ['consumption_kwh','estimated_bill_php','electricity_rate_php_kwh']:
        if not np.isfinite(b[c]).all() or (b[c]<0).any(): raise ValueError('Invalid values in '+c)
except Exception as e: st.error(f'Dataset validation: {e}'); st.stop()
with st.sidebar:
    household=st.selectbox('Household',['All households']+sorted(b.household_id.unique().tolist()))
    rate=st.number_input('Assumed future rate (PHP/kWh)',min_value=0.,value=12.,step=.5)
    horizon=st.slider('Forecast months',1,6,3)
    page=st.radio('Navigation',['Overview','Appliance analysis','Regression','Forecasting','Savings simulator','Decision support & reports','Data explorer'])
d=b if household=='All households' else b[b.household_id==household]
pa=a if household=='All households' else a[a.household_id==household]
pa=pa.assign(daily_kwh=pa.quantity*pa.rated_watts*pa.daily_hours*pa.duty_factor/1000)
monthly=d.groupby('billing_month',as_index=False).agg(mean_kwh=('consumption_kwh','mean'),mean_bill=('estimated_bill_php','mean'),total_kwh=('consumption_kwh','sum'))
if page=='Overview':
    cols=st.columns(4); cols[0].metric('Households',d.household_id.nunique()); cols[1].metric('Billing records',len(d)); cols[2].metric('Mean monthly kWh',f'{d.consumption_kwh.mean():,.1f}'); cols[3].metric('Mean estimated bill',f'₱{d.estimated_bill_php.mean():,.2f}')
    st.plotly_chart(px.line(monthly,x='billing_month',y='mean_kwh',markers=True,title='Average household consumption by month'),use_container_width=True)
    st.plotly_chart(px.histogram(d,x='consumption_kwh',title='Monthly consumption distribution'),use_container_width=True)
    st.plotly_chart(px.line(monthly,x='billing_month',y='mean_bill',title='Average estimated bill (PHP)'),use_container_width=True)
elif page=='Appliance analysis':
    summary=pa.groupby('appliance_type',as_index=False).daily_kwh.sum().sort_values('daily_kwh',ascending=False); st.plotly_chart(px.bar(summary,x='appliance_type',y='daily_kwh',title='Estimated daily appliance energy (kWh)'),use_container_width=True); st.dataframe(summary,use_container_width=True); st.caption('Calculated from rated watts × quantity × daily hours × duty factor. Not metered appliance measurements.')
elif page=='Regression':
    st.subheader('Random Forest Regression • one-month-ahead consumption')
    st.caption('Chronological holdout across households; actual previous-month usage is assumed available for each one-step prediction. Model uses all households regardless of display filter.')
    try:
        @st.cache_resource
        def train(data): return regression(data)
        model,test,m,baseline,cut=train(b); st.write('Test period begins:',cut); st.dataframe(pd.DataFrame({'Random Forest':m,'Previous month baseline':baseline})); view=test if household=='All households' else test[test.household_id==household]
        st.plotly_chart(px.scatter(view,x='consumption_kwh',y='predicted_kwh',title='Actual vs predicted (held-out months)'),use_container_width=True)
        st.plotly_chart(px.bar(x=FEATURES,y=model.feature_importances_,labels={'x':'Feature','y':'Importance'},title='Model feature importance (not causal)'),use_container_width=True)
        st.download_button('Download held-out predictions',view.to_csv(index=False),'predictions.csv','text/csv')
    except Exception as e: st.error(str(e))
elif page=='Forecasting':
    st.subheader('Damped-trend exponential smoothing')
    try:
        s,p,f,m,baseline=forecast(d,horizon); fig=go.Figure(); fig.add_scatter(x=s.index,y=s.values,name='Historical'); fig.add_scatter(x=p.index,y=p.values,name='Holdout forecast'); fig.add_scatter(x=f.index,y=f.values,name='Future forecast',line=dict(dash='dash')); fig.update_layout(yaxis_title='Average household kWh/month'); st.plotly_chart(fig,use_container_width=True); st.dataframe(pd.DataFrame({'Exponential smoothing':m,'Last-value baseline':baseline})); result=pd.DataFrame({'forecast_kwh':f,'estimated_bill_php':f*rate}); st.dataframe(result); st.download_button('Download forecast',result.to_csv(),'forecast.csv','text/csv'); st.caption('Point estimates only; future rate is user supplied. All-household forecast is mean per household, not community total.')
    except Exception as e: st.error(str(e))
elif page=='Savings simulator':
    k=st.number_input('Monthly consumption (kWh)',min_value=0.,value=float(round(d.consumption_kwh.mean(),2))); reduction=st.slider('Target reduction (%)',0,50,10); st.metric('Potential monthly savings',f'₱{k*rate*reduction/100:,.2f}'); st.metric('Estimated bill after reduction',f'₱{k*rate*(1-reduction/100):,.2f}'); st.subheader('Appliance calculator'); watts=st.number_input('Rated watts',min_value=0.,value=1000.); hours=st.slider('Daily operating hours',0.,24.,5.); duty=st.slider('Duty factor',0.,1.,.7); days=st.number_input('Billing days',1,31,30); energy=watts/1000*hours*duty*days; st.metric('Estimated appliance energy',f'{energy:.2f} kWh'); st.metric('Estimated appliance cost',f'₱{energy*rate:,.2f}'); st.caption('Scenario estimates exclude fixed charges, taxes and rate changes; actual savings may differ.')
elif page=='Decision support & reports':
    st.subheader('Evidence-linked review suggestions'); top=pa.groupby('appliance_type').daily_kwh.sum().sort_values(ascending=False); st.write(f'Largest estimated appliance category: {top.index[0]} ({top.iloc[0]:.1f} kWh/day across selected households). Review operating hours and efficiency without compromising essential needs.'); st.write('Compare monthly consumption to previous periods; investigate changes before drawing conclusions. High consumption alone does not prove inefficiency.'); st.download_button('Download monthly summary',monthly.to_csv(index=False),'monthly_summary.csv','text/csv'); st.download_button('Download appliance estimates',pa.to_csv(index=False),'appliance_estimates.csv','text/csv'); st.caption('Suggestions are screening aids, not verified findings or guaranteed savings.')
else:
    st.subheader('Dataset exploration'); st.write('Missing values in billing data'); st.dataframe(d.isna().sum().rename('missing')); st.dataframe(d,use_container_width=True); st.download_button('Download filtered records',d.to_csv(index=False),'billing_records.csv','text/csv')
