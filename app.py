from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from analytics import prepare,regression,forecast,FEATURES
st.set_page_config(page_title='PowerWise | Energy Intelligence',page_icon='⚡',layout='wide')
st.markdown("""<style>
.stApp {background-color:#F4F7FA;color:#162F46;}
[data-testid="stSidebar"] {background-color:#E8F1F3;}
[data-testid="stMetric"] {background:white;border:1px solid #DCE5ED;border-left:5px solid #168578;padding:16px;border-radius:12px;}
[data-testid="stMetricValue"] {color:#168578;font-weight:700;}
h1,h2,h3 {color:#162F46;}
.stPlotlyChart {background:white;padding:10px;border-radius:12px;}
</style>""",unsafe_allow_html=True)
st.title('⚡ PowerWise | Household Energy Intelligence')
st.caption('Lawrence C. Resomadero • BSIS • Agusan del Sur State University • Proposed locale: Sta. Cruz, Rosario, Agusan del Sur')
st.caption('Capstone 1 research prototype | Bundled dataset: synthetic')
px.defaults.color_discrete_sequence=['#168578','#162F46','#D5A23D','#647FC5']
BASE=Path(__file__).parent
@st.cache_data
def load(): return tuple(pd.read_csv(BASE/f) for f in ['households.csv','appliances.csv','monthly_bills.csv'])
h,a,b=load()
with st.sidebar:
    st.header('Data and filters')
    custom=st.checkbox('Use replacement CSV datasets')
    if custom:
        st.caption('Upload only de-identified records authorized for this app.')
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
    horizon=st.slider('Forecast months',1,12,3)
    page=st.radio('Navigation',['Overview','Appliance analysis','Regression','Forecasting','Savings simulator','Decision support & reports','Budget planner','Data explorer','Research information'])
d=b if household=='All households' else b[b.household_id==household]
pa=a if household=='All households' else a[a.household_id==household]
pa=pa.assign(daily_kwh=pa.quantity*pa.rated_watts*pa.daily_hours*pa.duty_factor/1000)
monthly=d.groupby('billing_month',as_index=False).agg(mean_kwh=('consumption_kwh','mean'),mean_bill=('estimated_bill_php','mean'),total_kwh=('consumption_kwh','sum'))
# Shared insights follow the active household filter.
if d.empty:
    st.error('No billing records for this selection.'); st.stop()
mean_kwh=float(d.consumption_kwh.mean())
mean_bill=float(d.estimated_bill_php.mean())
energy_by_type=pa.groupby('appliance_type').daily_kwh.sum().sort_values(ascending=False)
peak=monthly.loc[monthly.mean_kwh.idxmax()]
latest=monthly.iloc[-1]
source_note='User-supplied records (not independently verified)' if custom else 'Synthetic demonstration data'
insights=[f'The selected records average {mean_kwh:,.2f} kWh per household-month and PHP {mean_bill:,.2f} in estimated bills.',f'The highest recorded monthly mean is {peak.mean_kwh:,.2f} kWh in {peak.billing_month:%B %Y}.']
if len(monthly)>1:
    prev=float(monthly.iloc[-2].mean_kwh)
    if prev>0:
        change=(float(latest.mean_kwh)/prev-1)*100
        insights.append(f'The latest recorded month changed by {change:+.1f}% compared with the previous available month.')
if not energy_by_type.empty and energy_by_type.sum()>0:
    top_name=str(energy_by_type.index[0]); share=float(energy_by_type.iloc[0]/energy_by_type.sum()*100)
    insights.append(f'{top_name} accounts for {share:.1f}% of estimated appliance energy in the selection. These are calculations, not appliance meter readings.')
recommendations=['Review operating hours and appliance efficiency while preserving essential household needs.','Compare consumption over several months before concluding that energy use is inefficient.','Use the budget planner to set a feasible energy target; actual bills may include additional charges.']
if not energy_by_type.empty and energy_by_type.iloc[0]>0:
    recommendations.insert(0,f'Review {energy_by_type.index[0]} first because it is the largest estimated appliance category.')
st.sidebar.caption('Data source: '+source_note)
if page=='Overview':
    cols=st.columns(4); cols[0].metric('Households',d.household_id.nunique()); cols[1].metric('Billing records',len(d)); cols[2].metric('Mean monthly kWh',f'{d.consumption_kwh.mean():,.1f}'); cols[3].metric('Mean estimated bill',f'₱{d.estimated_bill_php.mean():,.2f}')
    st.plotly_chart(px.line(monthly,x='billing_month',y='mean_kwh',markers=True,title='Average household consumption by month'),use_container_width=True)
    st.subheader('Automatic analytical insights')
    for item in insights: st.write('• '+item)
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
        fig=px.scatter(view,x='consumption_kwh',y='predicted_kwh',title='Actual vs predicted (held-out months)',labels={'consumption_kwh':'Actual (kWh)','predicted_kwh':'Predicted (kWh)'})
        if not view.empty:
            lo=min(view.consumption_kwh.min(),view.predicted_kwh.min()); hi=max(view.consumption_kwh.max(),view.predicted_kwh.max())
            fig.add_scatter(x=[lo,hi],y=[lo,hi],mode='lines',name='Perfect prediction',line=dict(dash='dash',color='#D5A23D'))
        st.plotly_chart(fig,use_container_width=True)
        st.subheader('Model interpretation')
        st.write(f"Average absolute test error: {m['MAE (kWh)']:.2f} kWh; R²: {m['R²']:.3f}. R² measures explained variation relative to a mean baseline, not percentage accuracy.")
        st.write('The model has lower MAE than the previous-month baseline.' if m['MAE (kWh)']<baseline['MAE (kWh)'] else 'The model does not improve MAE over the previous-month baseline.')
        st.caption('Evaluation covers all eligible households. '+source_note+'; scores do not establish real-world accuracy.')
        st.plotly_chart(px.bar(x=FEATURES,y=model.feature_importances_,labels={'x':'Feature','y':'Importance'},title='Model feature importance (not causal)'),use_container_width=True)
        st.download_button('Download held-out predictions',view.to_csv(index=False),'predictions.csv','text/csv')
    except Exception as e: st.error(str(e))
elif page=='Forecasting':
    st.subheader('Damped-trend exponential smoothing')
    try:
        s,p,f,m,baseline=forecast(d,horizon); fig=go.Figure(); fig.add_scatter(x=s.index,y=s.values,name='Historical'); fig.add_scatter(x=p.index,y=p.values,name='Holdout forecast'); fig.add_scatter(x=f.index,y=f.values,name='Future forecast',line=dict(dash='dash')); fig.update_layout(yaxis_title='Average household kWh/month'); st.plotly_chart(fig,use_container_width=True); st.dataframe(pd.DataFrame({'Exponential smoothing':m,'Last-value baseline':baseline})); result=pd.DataFrame({'forecast_kwh':f,'estimated_bill_php':f*rate}); st.dataframe(result); st.download_button('Download forecast',result.to_csv(),'forecast.csv','text/csv'); st.write(f"Holdout MAE: {m['MAE (kWh)']:.2f} kWh versus {baseline['MAE (kWh)']:.2f} kWh for the last-value baseline."); st.write('Forecast beats the baseline on MAE.' if m['MAE (kWh)']<baseline['MAE (kWh)'] else 'Forecast does not beat the baseline on MAE.'); st.caption('Point estimates only; future rate is user supplied. All-household forecast is mean per household, not community total.')
    except Exception as e: st.error(str(e))
elif page=='Savings simulator':
    k=st.number_input('Monthly consumption (kWh)',min_value=0.,value=float(round(d.consumption_kwh.mean(),2))); reduction=st.slider('Target reduction (%)',0,50,10); st.metric('Potential monthly savings',f'₱{k*rate*reduction/100:,.2f}'); st.metric('Estimated bill after reduction',f'₱{k*rate*(1-reduction/100):,.2f}'); st.subheader('Appliance calculator'); watts=st.number_input('Rated watts',min_value=0.,value=1000.); hours=st.slider('Daily operating hours',0.,24.,5.); duty=st.slider('Duty factor',0.,1.,.7); days=st.number_input('Billing days',1,31,30); energy=watts/1000*hours*duty*days; st.metric('Estimated appliance energy',f'{energy:.2f} kWh'); st.metric('Estimated appliance cost',f'₱{energy*rate:,.2f}'); st.caption('Scenario estimates exclude fixed charges, taxes and rate changes; actual savings may differ.')
elif page=='Decision support & reports':
    st.subheader('Automatic decision support')
    for item in insights: st.write('• '+item)
    st.subheader('Recommended actions')
    for item in recommendations: st.write('• '+item)
    report='PowerWise | Executive analytical report\nData source: '+source_note+'\nSelection: '+household+'\n\nInsights\n'+'\n'.join(insights)+'\n\nRecommendations\n'+'\n'.join(recommendations)+'\n\nScenario estimates are not guaranteed savings. Synthetic records are not evidence about actual Sta. Cruz households.'
    st.download_button('Download executive report',report,'powerwise_report.txt','text/plain')
    st.download_button('Download monthly summary',monthly.to_csv(index=False),'monthly_summary.csv','text/csv')
    st.download_button('Download appliance estimates',pa.to_csv(index=False),'appliance_estimates.csv','text/csv')
elif page=='Budget planner':
    st.subheader('Monthly electricity budget planner')
    budget=st.number_input('Monthly energy budget (PHP)',min_value=0.,value=2000.,step=100.)
    current=st.number_input('Current monthly consumption (kWh)',min_value=0.,value=round(mean_kwh,2))
    if rate>0:
        target=budget/rate; cut=max(0.,current-target)
        c1,c2,c3=st.columns(3)
        c1.metric('Budget energy allowance',f'{target:,.1f} kWh')
        c2.metric('Required reduction',f'{cut:,.1f} kWh')
        c3.metric('Estimated current expense',f'₱{current*rate:,.2f}')
        st.write(f'Target reduction: {100*cut/current:.1f}% of current usage.' if current>0 else 'Current usage is zero.')
    else: st.info('Enter a positive assumed electricity rate in the sidebar.')
    st.caption('Energy-only estimate; fixed charges and taxes are excluded. Do not reduce essential energy use to meet a budget.')
    st.subheader('Appliance what-if scenario')
    if not pa.empty:
        options=sorted(pa.appliance_type.unique()); kind=st.selectbox('Appliance category',options)
        rows=pa[pa.appliance_type==kind]
        factor=st.slider('Reduce operating hours by (%)',0,50,10)
        per_household=rows.daily_kwh.sum()/d.household_id.nunique()*30*factor/100
        st.metric('Estimated monthly energy saved per selected household',f'{per_household:.2f} kWh')
        st.metric('Estimated monthly savings per selected household',f'₱{per_household*rate:,.2f}')
        st.caption('Uses average estimated daily energy across the selected households over 30 days, assuming proportional change in usage. Not a metered result.')
elif page=='Research information':
    st.subheader('Capstone Project 1 | Research information')
    st.markdown('**PowerWise: Household Electricity Consumption and Bill Forecasting Using Regression and Time-Series Analysis with an Interactive Decision Support Dashboard in Barangay Sta. Cruz, Rosario, Agusan del Sur**')
    st.write('Researcher: Lawrence C. Resomadero')
    st.write('Program: Bachelor of Science in Information Systems (BSIS)')
    st.write('Institution: Agusan del Sur State University')
    st.write('Methods: Random Forest Regression and damped-trend Exponential Smoothing.')
    st.write('Purpose: Support household energy budgeting and conservation planning.')
    st.caption('Bundled records are synthetic; local data collection, permissions and real-world validation are still required.')
else:
    st.subheader('Dataset exploration'); st.write('Missing values in billing data'); st.dataframe(d.isna().sum().rename('missing')); st.dataframe(d,use_container_width=True); st.download_button('Download filtered records',d.to_csv(index=False),'billing_records.csv','text/csv')
