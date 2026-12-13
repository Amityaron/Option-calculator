import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title='Volatility Harvesting', layout='wide')
st.title('Volatility Harvesting Research Lab')
st.caption('Historical estimates from Yahoo Finance | Theoretical growth and optimal allocation')

PERIODS = {'1 Month': 1, '6 Months': 6, '1 Year': 12,
           '5 Years': 60, '10 Years': 120, '20 Years': 240, '30 Years': 360}

@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker):
    df = yf.download(ticker, period='max', interval='1d',
                     auto_adjust=True, progress=False, threads=False,
                     multi_level_index=False)
    if df is None or df.empty or 'Close' not in df:
        raise ValueError('No price history returned by Yahoo Finance.')
    p = df['Close']
    if isinstance(p, pd.DataFrame):
        p = p.iloc[:, 0]
    p = pd.to_numeric(p, errors='coerce').dropna()
    p.index = pd.DatetimeIndex(p.index).tz_localize(None)
    p = p[~p.index.duplicated(keep='last')].sort_index()
    return p[p > 0]


def historical_stats(p, sessions):
    rows = []
    for label, months in PERIODS.items():
        end = p.index[-1]
        target = end - pd.DateOffset(months=months)
        # Include the last close on or before the requested start.
        i = p.index.searchsorted(target, side='right') - 1
        full = i >= 0
        q = p.iloc[max(0, i):]
        ret = q.pct_change(fill_method=None).dropna()
        row = dict(Period=label, Start=q.index[0].date(), End=end.date(),
                   Observations=len(ret), Status='Full' if full else 'Insufficient history')
        for name in ['Daily Mean', 'Mean', 'Volatility', 'Variance', 'CAGR', 'Total Return', 'Log Growth']:
            row[name] = np.nan
        if full and len(ret) >= 2:
            years = (q.index[-1] - q.index[0]).days / 365.2425
            if years > 0:
                row.update({'Daily Mean': ret.mean(), 'Mean': ret.mean()*sessions,
                            'Volatility': ret.std(ddof=0)*np.sqrt(sessions),
                            'Variance': ret.var(ddof=0)*sessions,
                            'CAGR': np.expm1(np.log(q.iloc[-1]/q.iloc[0])/years),
                            'Total Return': q.iloc[-1]/q.iloc[0]-1,
                            'Log Growth': np.log1p(ret).mean()*sessions})
        rows.append(row)
    return pd.DataFrame(rows).set_index('Period')


def growth(mu, sigma, w, leverage, bond_log, cost):
    a = leverage*w
    gx = mu - sigma**2/2
    gp = (1-w)*bond_log + a*mu - w*cost - a*a*sigma**2/2
    return gx, gp


def optimal_weight(mu, sigma, leverage, bond_log, cost):
    numerator = leverage*mu-bond_log-cost
    if sigma == 0:
        return np.where(np.asarray(numerator)>0, 1., 0.)
    return np.clip(numerator/(leverage**2*sigma**2), 0, 1)


def terminal(g, years, tax, realized_fraction=0):
    # Stylized positive-profit realization: net realized profits are reinvested.
    # This is NOT lot-level taxation of actual rebalancing trades.
    value = np.ones_like(np.asarray(g, dtype=float))
    basis = value.copy()
    annual_return = np.expm1(g)
    for _ in range(years):
        profit = value*annual_return
        realized = np.maximum(profit, 0)*realized_fraction
        tax_paid = tax*realized
        value = value+profit-tax_paid
        basis = basis+realized-tax_paid
    return value-tax*np.maximum(value-basis, 0)


def after_tax_cagr(g, years, tax, realized_fraction=0):
    return np.expm1(np.log(terminal(g, years, tax, realized_fraction))/years)

st.subheader('Choose base asset')
with st.form('asset_selection'):
    ticker_input = st.text_input('Yahoo Finance ticker', value='', placeholder='QQQ / SPY / ACWI')
    submitted = st.form_submit_button('Load historical statistics', type='primary')
if submitted:
    st.session_state['active_ticker'] = ticker_input.strip().upper()
ticker = st.session_state.get('active_ticker', '')
if not ticker:
    st.info('Enter a ticker and click Load historical statistics to begin.')
    st.stop()
with st.sidebar:
    sessions = st.number_input('Trading sessions per year', 1, 366, 252)
    if st.button('Refresh Yahoo data'):
        load_prices.clear()

try:
    with st.spinner('Downloading adjusted prices...'):
        prices = load_prices(ticker)
    if len(prices) < 3:
        raise ValueError('Too few observations.')
except Exception as exc:
    st.error(f'Cannot load {ticker}: {exc}')
    st.stop()

stats = historical_stats(prices, sessions)
st.subheader(f'1. Historical statistics — {ticker}')
st.caption(f'Available prices: {prices.index[0].date()} to {prices.index[-1].date()} | Annualized daily mean and population volatility')
display_stats = stats.rename(columns={'Mean':'Annualized Arithmetic Mean', 'Volatility':'Annualized Volatility', 'Variance':'Annualized Variance', 'CAGR':'Historical CAGR (annualized)', 'Total Return':'Actual Period Return', 'Log Growth':'Annualized Log Growth', 'Daily Mean':'Average Daily Return'})
display_stats = display_stats[['Start','End','Observations','Status','Actual Period Return','Average Daily Return','Annualized Arithmetic Mean','Annualized Volatility','Annualized Variance','Historical CAGR (annualized)','Annualized Log Growth']]
formatted = display_stats.style.format({**{k:'{:.2%}' for k in ['Annualized Arithmetic Mean','Annualized Volatility','Historical CAGR (annualized)','Actual Period Return','Annualized Log Growth']}, 'Average Daily Return':'{:.4%}', 'Annualized Variance':'{:.5f}'}, na_rep='N/A')
st.dataframe(formatted, use_container_width=True)
st.info('Average Daily Return is the arithmetic average of daily returns. Annualized Arithmetic Mean = daily mean × trading sessions. Actual Period Return is the actual compounded gain/loss during the selected window. Short-window annualized statistics are not forecasts.')
st.download_button('Download historical statistics (CSV)', stats.to_csv(), f'{ticker}_statistics.csv', 'text/csv')
valid = stats.index[stats['Mean'].notna()].tolist()
if not valid:
    st.warning('No complete requested period is available.')
    st.stop()
selected = st.selectbox('Historical estimation window', valid, index=valid.index('10 Years') if '10 Years' in valid else len(valid)-1)
row = stats.loc[selected]
manual = st.checkbox('Override historical mean and volatility manually')
if len(valid) and PERIODS[selected] <= 6:
    st.warning('Short estimation window: annualized mean and volatility may be unstable.')
if manual:
    key = f'{ticker}_{selected}_{sessions}'
    a,b = st.columns(2)
    mu = a.number_input('Annualized arithmetic mean (%)', value=float(row['Mean']*100), step=.25, key='mu_'+key)/100
    sigma = b.number_input('Annualized volatility (%)', min_value=0., value=float(row['Volatility']*100), step=.25, key='sigma_'+key)/100
else:
    mu, sigma = float(row['Mean']), float(row['Volatility'])

cols=st.columns(4)
cols[0].metric('Annualized mean (μ)', f'{mu:.2%}')
cols[1].metric('Annualized volatility (σ)', f'{sigma:.2%}')
cols[2].metric('Historical CAGR', f"{row['CAGR']:.2%}")
cols[3].metric('Historical total return', f"{row['Total Return']:.2%}")

st.subheader('2. Portfolio controls')
# Synchronize the two sliders so the allocation always sums to 100%.
def sync_bond():
    st.session_state.bond_weight = 100.0 - st.session_state.leveraged_weight

def sync_leveraged():
    st.session_state.leveraged_weight = 100.0 - st.session_state.bond_weight

if 'leveraged_weight' not in st.session_state:
    st.session_state.leveraged_weight = 50.0
if 'bond_weight' not in st.session_state:
    st.session_state.bond_weight = 50.0
col1, col2 = st.columns(2)
with col1:
    w = st.slider('Leveraged asset weight (%)', 0., 100., step=.5,
                  key='leveraged_weight', on_change=sync_bond)/100
    leverage = st.slider('Leverage multiplier', 1., 5., 3., .25)
with col2:
    st.slider('Bond weight (%)', 0., 100., step=.5,
              key='bond_weight', on_change=sync_leveraged)
    r = st.slider('Bond annual rate (%)', 0., 15., 5., .25)/100
st.progress(w, text=f'Leveraged asset: {w:.1%} | Bonds: {1-w:.1%}')
st.metric('Effective exposure to base asset', f'{leverage*w:.1%}')
with st.expander('Advanced settings — costs and tax'):
    rate_type = st.radio('Bond rate convention', ['Effective annual yield', 'Model annual log rate'], index=1)
    bond_log = np.log1p(r) if rate_type == 'Effective annual yield' else r
    cost = st.slider('Total annual leveraged fund cost (%)', 0., 25., 0., .25)/100
    tax = st.slider('Capital gains tax (%)', 0, 50, 25)/100
    realization = st.slider('Fraction of positive annual portfolio profit realized (%)', 0, 100, 20)/100
    years = st.slider('Investment horizon (years)', 1, 50, 20)
    capital = st.number_input('Initial capital', min_value=1., value=1_000_000., step=10_000.)

st.subheader('3. Interactive winning regions')
st.latex(r'(Lw_2-1)\mu+w_1r-w_2c>\frac{L^2w_2^2-1}{2}\sigma^2')
a=leverage*w
left=(a-1)*mu+(1-w)*bond_log-w*cost
right=(a*a-1)*sigma*sigma/2
gx,gp=growth(mu,sigma,w,leverage,bond_log,cost)
st.write(f'Left: {left:.3%} | Right: {right:.3%} | Log-growth advantage: {gp-gx:+.3%}')
st.caption('Before-tax inequality shown above. After-tax regions use the separate simplified realization model.')
mode=st.radio('Winning region based on', ['Before tax','After tax (approximation)'], horizontal=True)
max_sigma=max(.70,sigma*1.15)
min_mu=min(-.10,mu-.03)
max_mu=max(.35,mu+.03)
x=np.linspace(0,max_sigma,301)
y=np.linspace(min_mu,max_mu,301)
S,M=np.meshgrid(x,y)
GX,GP=growth(M,S,w,leverage,bond_log,cost)
if mode=='After tax (approximation)':
    D=after_tax_cagr(GP,years,tax,realization)-after_tax_cagr(GX,years,tax,0)
else:
    D=GP-GX
Z=np.where(D>1e-10,1,np.where(D< -1e-10,-1,0))
fig=go.Figure(go.Heatmap(x=x*100,y=y*100,z=Z,zmin=-1,zmax=1,
    colorscale=[[0,'#f5a4a4'],[.4999,'#f5a4a4'],[.5,'#d0d5dd'],[.5001,'#a8dfb2'],[1,'#a8dfb2']],
    showscale=False,hoverinfo='skip'))
if np.min(D)<0<np.max(D):
    fig.add_trace(go.Contour(x=x*100,y=y*100,z=D,contours=dict(start=0,end=0,size=1,coloring='none'),line=dict(color='black',width=2),showscale=False,hoverinfo='skip',name='Break-even'))
fig.add_trace(go.Scatter(x=[sigma*100],y=[mu*100],mode='markers',marker=dict(size=13,color='#2563eb',line=dict(color='white',width=2)),name=f'{ticker} / selected parameters',hovertemplate='Volatility: %{x:.2f}%<br>Mean: %{y:.2f}%<extra></extra>'))
fig.update_layout(xaxis_title='Annualized volatility σ (%)',yaxis_title='Annualized arithmetic mean μ (%)',height=540,margin=dict(l=20,r=20,t=20,b=20))
st.plotly_chart(fig,use_container_width=True)
st.markdown('🟢 Portfolio wins · 🔴 Base asset wins · ⚪ Equal · 🔵 Selected parameters')

st.subheader('4. Growth comparison and optimal weights')
opt=float(optimal_weight(mu,sigma,leverage,bond_log,cost))
weights=np.linspace(0,1,1001)
_,curve=growth(mu,sigma,weights,leverage,bond_log,cost)
net_curve=after_tax_cagr(curve,years,tax,realization)
# Under this fixed-realization approximation terminal value is monotone in g.
# A separate tax-dependent optimum would require weight-dependent actual realizations.
_,opt_g=growth(mu,sigma,opt,leverage,bond_log,cost)
results=[]
for name,weight,g,fraction in [('Base asset',np.nan,gx,0),('Selected portfolio',w,gp,realization),('50/50 portfolio',.5,growth(mu,sigma,.5,leverage,bond_log,cost)[1],realization),('Optimal portfolio',opt,opt_g,realization)]:
    results.append({'Strategy':name,'Leveraged Weight':weight,'Log Growth':g,'CAGR Before Tax':np.expm1(g),'CAGR After Tax':float(after_tax_cagr(g,years,tax,fraction)),'Final Capital After Tax':float(capital*terminal(g,years,tax,fraction))})
result=pd.DataFrame(results).set_index('Strategy')
st.dataframe(result.style.format({**{k:'{:.2%}' for k in result.columns if k!='Final Capital After Tax'},'Final Capital After Tax':'{:,.0f}'},na_rep='—'),use_container_width=True)
c1,c2,c3=st.columns(3)
c1.metric('Optimal leveraged weight',f'{opt:.2%}')
c2.metric('Optimal bond weight',f'{1-opt:.2%}')
c3.metric('Effective exposure',f'{leverage*opt:.2f}x')
st.latex(r'w_2^*=\operatorname{clip}_{[0,1]}\left(\frac{L\mu-r-c}{L^2\sigma^2}\right)')
fig2=go.Figure()
fig2.add_scatter(x=weights*100,y=np.expm1(curve)*100,name='Portfolio before tax')
fig2.add_scatter(x=weights*100,y=net_curve*100,name='Portfolio after tax')
fig2.add_hline(y=np.expm1(gx)*100,line_dash='dash',annotation_text='Base before tax')
fig2.add_hline(y=float(after_tax_cagr(gx,years,tax))*100,line_dash='dot',annotation_text='Base after tax')
fig2.add_vline(x=opt*100,line_dash='dash',line_color='green',annotation_text=f'Optimal {opt:.1%}')
fig2.add_vline(x=w*100,line_dash='dot',line_color='orange')
fig2.update_layout(xaxis_title='Leveraged allocation (%)',yaxis_title='Modeled annual CAGR (%)',height=420)
st.plotly_chart(fig2,use_container_width=True)
st.caption('Model: daily fixed weights, constant bond rate, synthetic leverage, second-order log-growth approximation. Annualized daily volatility is a scaling convention. Tax is a simplified positive-profit realization model, not actual rebalancing tax or tax-lot accounting. Historical estimates are not forecasts.')
