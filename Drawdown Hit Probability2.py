
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Drawdown & Put ITM Probability",
    layout="wide"
)

st.title("Drawdown & Put ITM Probability")

st.write(
    "Historical probability of hitting a drawdown "
    "using future LOWs and expiration CLOSE prices."
)


# =====================================================
# SIDEBAR CONTROLS
# =====================================================

st.sidebar.header("Inputs")

ticker = st.sidebar.text_input(
    "Ticker",
    value="SPY"
).strip().upper()

start_date = st.sidebar.text_input(
    "Start date (YYYY-MM-DD)",
    value="2008-01-01"
).strip()


# -----------------------------------------------------
# Horizons
# -----------------------------------------------------

default_horizons = [
    1, 3, 5, 10, 15, 20, 25,
    30, 50, 60, 90, 100, 150
]

horizons = st.sidebar.multiselect(
    "Horizons (Trading days)",
    options=list(range(1, 1501)),
    default=default_horizons
)

horizons = sorted(set(horizons))


# -----------------------------------------------------
# Thresholds
# -----------------------------------------------------

threshold_options = [
    1, 2, 3, 4, 5, 7, 10, 12,
    15, 20, 25, 30, 35, 40, 50,
    55, 60, 70, 80, 85, 90
]

thresholds_pct = st.sidebar.multiselect(
    "Thresholds (%)",
    options=threshold_options,
    default=threshold_options
)

thresholds = sorted([
    x / 100.0 for x in set(thresholds_pct)
])


# -----------------------------------------------------
# Base price definition
# -----------------------------------------------------

base_mode = st.sidebar.selectbox(
    "Base definition",
    options=[
        "(High + Low) / 2",
        "Close",
        "Low + alpha*(High-Low)"
    ],
    index=0
)

alpha = 0.5

if base_mode == "Low + alpha*(High-Low)":

    alpha = st.sidebar.slider(
        "alpha",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05
    )


run = st.sidebar.button(
    "Run",
    type="primary"
)


# =====================================================
# DOWNLOAD DATA
# =====================================================

@st.cache_data(
    show_spinner=False,
    ttl=3600
)
def download_ohlc(
    ticker_: str,
    start_: str
) -> pd.DataFrame:

    df = yf.download(
        ticker_,
        start=start_,
        auto_adjust=True,
        progress=False
    )

    return df


# =====================================================
# GET OHLC COLUMN
# =====================================================

def get_col(
    df: pd.DataFrame,
    col: str,
    ticker_: str
) -> pd.Series:

    if isinstance(df.columns, pd.MultiIndex):

        if (col, ticker_) in df.columns:
            return df[(col, ticker_)]

        if (ticker_, col) in df.columns:
            return df[(ticker_, col)]

        matches = [
            c for c in df.columns
            if col in c
        ]

        if not matches:
            raise RuntimeError(
                f"Could not find {col} "
                f"in columns: {df.columns}"
            )

        return df[matches[0]]

    if col not in df.columns:

        raise RuntimeError(
            f"Could not find {col} "
            f"in columns: {df.columns}"
        )

    return df[col]


# =====================================================
# PREPARE DATA
# =====================================================

def prepare_data(
    df: pd.DataFrame,
    ticker_: str,
    base_mode_: str,
    alpha_: float
):

    high = get_col(
        df, "High", ticker_
    ).astype(float)

    low = get_col(
        df, "Low", ticker_
    ).astype(float)

    close = get_col(
        df, "Close", ticker_
    ).astype(float)

    data = pd.concat(
        [high, low, close],
        axis=1,
        keys=["High", "Low", "Close"]
    )

    data = (
        data
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .sort_index()
    )

    data = data.loc[
        ~data.index.duplicated(keep="last")
    ]

    data = data.loc[
        (data["High"] > 0)
        & (data["Low"] > 0)
        & (data["Close"] > 0)
    ].copy()

    if data.empty:
        raise ValueError(
            "No valid historical OHLC data."
        )

    # Base price definition

    if base_mode_ == "(High + Low) / 2":

        data["Base"] = (
            data["High"] + data["Low"]
        ) / 2.0

    elif base_mode_ == "Close":

        data["Base"] = data["Close"]

    else:

        data["Base"] = (
            data["Low"]
            + alpha_
            * (data["High"] - data["Low"])
        )

    return data


# =====================================================
# COMPUTE MINIMUM FUTURE LOW
# =====================================================

def compute_future_min_low(
    low: pd.Series,
    days: int
) -> pd.Series:

    # For each day t:
    #
    # min(
    #     Low[t+1],
    #     Low[t+2],
    #     ...
    #     Low[t+days]
    # )
    #
    # The current day is excluded.

    min_future_low = (
        low
        .rolling(
            window=days,
            min_periods=days
        )
        .min()
        .shift(-days)
    )

    return min_future_low


# =====================================================
# COMPUTE ORIGINAL DRAWDOWN TABLE
# =====================================================

def compute_table(
    df: pd.DataFrame,
    ticker_: str,
    horizons_: list[int],
    thresholds_: list[float],
    base_mode_: str,
    alpha_: float
):

    data = prepare_data(
        df=df,
        ticker_=ticker_,
        base_mode_=base_mode_,
        alpha_=alpha_
    )

    low = data["Low"]
    base = data["Base"]

    horizon_labels = [
        f"{h} days"
        for h in horizons_
    ]

    threshold_labels = [
        f"{x * 100:g}%"
        for x in thresholds_
    ]

    result = np.full(
        (
            len(horizons_),
            len(thresholds_)
        ),
        np.nan,
        dtype=float
    )

    window_counts = []

    for i, h in enumerate(horizons_):

        min_future_low = (
            compute_future_min_low(
                low=low,
                days=h
            )
        )

        mask = (
            min_future_low.notna()
            & base.notna()
            & (base > 0)
        )

        total_windows = int(mask.sum())

        window_counts.append(
            total_windows
        )

        if total_windows == 0:
            continue

        drawdown = (
            min_future_low[mask]
            / base[mask]
        ) - 1.0

        for j, thr in enumerate(thresholds_):

            result[i, j] = (
                drawdown <= -thr
            ).mean() * 100.0

    table = pd.DataFrame(
        result,
        index=horizon_labels,
        columns=threshold_labels
    )

    return (
        table,
        window_counts,
        (
            data.index.min().date(),
            data.index.max().date()
        )
    )


# =====================================================
# PUT ITM PROBABILITY CALCULATOR
# =====================================================

def compute_put_itm_probability(
    df: pd.DataFrame,
    ticker_: str,
    days: int,
    threshold_pct: float,
    base_mode_: str,
    alpha_: float
):

    data = prepare_data(
        df=df,
        ticker_=ticker_,
        base_mode_=base_mode_,
        alpha_=alpha_
    )

    low = data["Low"]
    close = data["Close"]
    base = data["Base"]

    threshold = threshold_pct / 100.0

    # -------------------------------------------------
    # Strike price for each historical starting day
    # -------------------------------------------------

    strike = base * (1.0 - threshold)

    # -------------------------------------------------
    # Minimum future LOW
    # -------------------------------------------------

    min_future_low = compute_future_min_low(
        low=low,
        days=days
    )

    # -------------------------------------------------
    # Closing price on expiration day
    # -------------------------------------------------

    expiration_close = close.shift(-days)

    # -------------------------------------------------
    # Valid historical windows
    # -------------------------------------------------

    mask = (
        min_future_low.notna()
        & expiration_close.notna()
        & strike.notna()
        & (base > 0)
    )

    total_windows = int(mask.sum())

    if total_windows == 0:

        raise ValueError(
            "Not enough historical data "
            "for the selected horizon."
        )

    # -------------------------------------------------
    # Probability of entering ITM at least once
    # -------------------------------------------------

    touch_itm = (
        min_future_low[mask]
        < strike[mask]
    )

    # -------------------------------------------------
    # Probability of expiring ITM
    # -------------------------------------------------

    expire_itm = (
        expiration_close[mask]
        < strike[mask]
    )

    # -------------------------------------------------
    # Touched ITM but recovered before expiration
    # -------------------------------------------------

    touched_and_recovered = (
        touch_itm
        & ~expire_itm
    )

    # -------------------------------------------------
    # Never entered ITM
    # -------------------------------------------------

    never_itm = ~touch_itm

    # -------------------------------------------------
    # Expired ATM or OTM
    # -------------------------------------------------

    expire_not_itm = ~expire_itm

    # -------------------------------------------------
    # Conditional probability
    # P(Expire ITM | Touched ITM)
    # -------------------------------------------------

    if touch_itm.sum() > 0:

        conditional_probability = (
            expire_itm[touch_itm].mean()
            * 100.0
        )

    else:

        conditional_probability = np.nan

    # -------------------------------------------------
    # Latest price and illustrative strike
    # -------------------------------------------------

    latest_close = float(
        close.iloc[-1]
    )

    current_strike = (
        latest_close
        * (1.0 - threshold)
    )

    # -------------------------------------------------
    # Results
    # -------------------------------------------------

    return {

        "touch_probability":
            float(touch_itm.mean() * 100),

        "expiration_probability":
            float(expire_itm.mean() * 100),

        "never_itm_probability":
            float(never_itm.mean() * 100),

        "recovery_probability":
            float(
                touched_and_recovered.mean() * 100
            ),

        "expire_not_itm_probability":
            float(expire_not_itm.mean() * 100),

        "conditional_probability":
            float(conditional_probability),

        "touch_count":
            int(touch_itm.sum()),

        "expiration_count":
            int(expire_itm.sum()),

        "never_itm_count":
            int(never_itm.sum()),

        "recovery_count":
            int(touched_and_recovered.sum()),

        "expire_not_itm_count":
            int(expire_not_itm.sum()),

        "total_windows":
            total_windows,

        "latest_close":
            latest_close,

        "current_strike":
            current_strike,

        "latest_date":
            data.index.max().date(),

        "data_start":
            data.index.min().date(),

        "data_end":
            data.index.max().date()
    }


# =====================================================
# SESSION STATE
# =====================================================

if "table_result" not in st.session_state:

    st.session_state["table_result"] = None

if "put_result" not in st.session_state:

    st.session_state["put_result"] = None


# =====================================================
# RUN ORIGINAL DRAWDOWN TABLE
# =====================================================

if run:

    st.session_state["table_result"] = None

    if not horizons:

        st.error(
            "Please select at least one horizon."
        )

    elif not thresholds:

        st.error(
            "Please select at least one threshold."
        )

    else:

        try:

            with st.spinner(
                "Downloading historical data..."
            ):

                df = download_ohlc(
                    ticker,
                    start_date
                )

            if df.empty:

                st.error(
                    "No data returned from yfinance. "
                    "Check ticker/start date."
                )

            else:

                with st.spinner(
                    "Computing drawdown table..."
                ):

                    table, counts, date_range = (
                        compute_table(
                            df=df,
                            ticker_=ticker,
                            horizons_=horizons,
                            thresholds_=thresholds,
                            base_mode_=base_mode,
                            alpha_=alpha
                        )
                    )

                st.session_state["table_result"] = {

                    "table": table,

                    "counts": counts,

                    "date_range": date_range,

                    "ticker": ticker,

                    "horizons": horizons,

                    "base_mode": base_mode,

                    "params": (
                        ticker,
                        start_date,
                        tuple(horizons),
                        tuple(thresholds),
                        base_mode,
                        alpha
                    )
                }

        except Exception as e:

            st.error(str(e))


# =====================================================
# DISPLAY ORIGINAL TABLE
# =====================================================

st.header("1. Drawdown Probability Table")

table_result = st.session_state["table_result"]

current_table_params = (
    ticker,
    start_date,
    tuple(horizons),
    tuple(thresholds),
    base_mode,
    alpha
)

if (
    table_result is not None
    and table_result["params"] == current_table_params
):

    table = table_result["table"]

    counts = table_result["counts"]

    dmin, dmax = table_result["date_range"]

    table_ticker = table_result["ticker"]

    table_horizons = table_result["horizons"]

    st.subheader(
        f"Ticker: {table_ticker}"
    )

    st.caption(
        f"Data range: {dmin} → {dmax} | "
        f"Base: {table_result['base_mode']}"
    )

    st.markdown(
        "**Event definition:** "
        "For each start day *t* and horizon *h*, "
        "calculate `min(Low[t+1..t+h])` and check "
        "whether it is less than or equal to "
        "`Base[t] × (1 - Threshold)`."
    )

    # -------------------------------------------------
    # Probability table
    # -------------------------------------------------

    styled_table = (
        table.style
        .format(
            "{:.2f}%",
            na_rep="N/A"
        )
    )

    st.dataframe(
        styled_table,
        use_container_width=True
    )

    # -------------------------------------------------
    # Rolling window counts
    # -------------------------------------------------

    counts_df = pd.DataFrame({

        "Horizon": [
            f"{h} days"
            for h in table_horizons
        ],

        "Windows used": counts
    })

    st.markdown(
        "### Rolling window counts"
    )

    st.dataframe(
        counts_df,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------------------
    # Download CSV
    # -------------------------------------------------

    csv = table.to_csv(
        index=True
    ).encode("utf-8")

    st.download_button(

        "Download table as CSV",

        data=csv,

        file_name=(
            f"{table_ticker}_drawdown_table.csv"
        ),

        mime="text/csv"
    )

else:

    st.info(
        "Set the parameters on the left "
        "and click Run to calculate the table."
    )


# =====================================================
# INDEPENDENT PUT ITM CALCULATOR
# =====================================================

st.divider()

st.header("2. Put ITM Probability Calculator")

st.write(
    "Enter the number of trading days until expiration "
    "and the percentage distance between the underlying "
    "price and the put strike."
)

st.caption(
    f"Selected ticker: {ticker} | "
    f"Historical start date: {start_date} | "
    f"Base definition: {base_mode}"
)


# =====================================================
# CALCULATOR INPUTS
# =====================================================

col1, col2 = st.columns(2)

with col1:

    put_days = st.number_input(

        "Days (Trading days)",

        min_value=1,

        max_value=1500,

        value=60,

        step=1,

        key="put_days"
    )

with col2:

    put_threshold = st.number_input(

        "Threshold (%)",

        min_value=0.1,

        max_value=99.0,

        value=20.0,

        step=0.5,

        format="%.2f",

        key="put_threshold"
    )


# =====================================================
# HORIZON INFORMATION
# =====================================================

approx_months = put_days / 21.0

approx_years = put_days / 252.0

st.caption(
    f"{put_days} trading days ≈ "
    f"{approx_months:.2f} months ≈ "
    f"{approx_years:.2f} years"
)


# =====================================================
# CALCULATE BUTTON
# =====================================================

calculate_put = st.button(

    "Calculate Put Probability",

    type="primary",

    key="calculate_put"
)


# =====================================================
# RUN PUT CALCULATION
# =====================================================

if calculate_put:

    st.session_state["put_result"] = None

    try:

        with st.spinner(
            "Downloading historical data..."
        ):

            put_df = download_ohlc(
                ticker,
                start_date
            )

        if put_df.empty:

            st.error(
                "No historical data returned."
            )

        else:

            with st.spinner(
                "Calculating put probabilities..."
            ):

                put_result = (
                    compute_put_itm_probability(

                        df=put_df,

                        ticker_=ticker,

                        days=int(put_days),

                        threshold_pct=float(
                            put_threshold
                        ),

                        base_mode_=base_mode,

                        alpha_=alpha
                    )
                )

            put_result["ticker"] = ticker

            put_result["days"] = int(
                put_days
            )

            put_result["threshold_pct"] = float(
                put_threshold
            )

            put_result["base_mode"] = base_mode

            put_result["params"] = (

                ticker,

                start_date,

                int(put_days),

                float(put_threshold),

                base_mode,

                alpha
            )

            st.session_state["put_result"] = (
                put_result
            )

    except Exception as e:

        st.error(str(e))


# =====================================================
# DISPLAY PUT RESULTS
# =====================================================

result = st.session_state["put_result"]

current_put_params = (

    ticker,

    start_date,

    int(put_days),

    float(put_threshold),

    base_mode,

    alpha
)

if (
    result is not None
    and result["params"] == current_put_params
):

    st.divider()

    st.subheader(
        f"Results for {result['ticker']}"
    )

    st.caption(

        f"Horizon: {result['days']} trading days | "

        f"Threshold: "
        f"{result['threshold_pct']:.2f}% | "

        f"Historical data: "
        f"{result['data_start']} → "
        f"{result['data_end']}"
    )

    # =================================================
    # PRICE AND STRIKE INFORMATION
    # =================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(

            "Latest Close Price",

            f"{result['latest_close']:,.2f}"
        )

    with col2:

        st.metric(

            "Implied Put Strike",

            f"{result['current_strike']:,.2f}"
        )

    with col3:

        st.metric(

            "Threshold",

            f"{result['threshold_pct']:.2f}%"
        )

    with col4:

        st.metric(

            "Historical Windows",

            f"{result['total_windows']:,}"
        )

    st.caption(
        f"Latest price date: {result['latest_date']}. "
        "Prices are based on adjusted historical data "
        "and the latest available closing price."
    )

    st.divider()

    # =================================================
    # MAIN PROBABILITY RESULTS
    # =================================================

    st.markdown("### Main Probabilities")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(

            "Probability of Touching ITM",

            f"{result['touch_probability']:.2f}%"
        )

        st.caption(
            "Put enters ITM at least once "
            "during the selected period."
        )

        st.progress(
            float(
                result["touch_probability"]
                / 100.0
            )
        )

    with col2:

        st.metric(

            "Probability of Expiring ITM",

            f"{result['expiration_probability']:.2f}%"
        )

        st.caption(
            "Put is ITM at the end "
            "of the selected period."
        )

        st.progress(
            float(
                result["expiration_probability"]
                / 100.0
            )
        )

    with col3:

        st.metric(

            "Probability of Never Touching ITM",

            f"{result['never_itm_probability']:.2f}%"
        )

        st.caption(
            "Put never enters ITM "
            "during the selected period."
        )

        st.progress(
            float(
                result["never_itm_probability"]
                / 100.0
            )
        )

    # =================================================
    # ADDITIONAL PROBABILITIES
    # =================================================

    st.markdown("### Additional Probabilities")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(

            "Touched ITM & Recovered",

            f"{result['recovery_probability']:.2f}%"
        )

        st.caption(
            "Entered ITM at least once "
            "but expired ATM or OTM."
        )

    with col2:

        st.metric(

            "Expired ATM or OTM",

            f"{result['expire_not_itm_probability']:.2f}%"
        )

        st.caption(
            "Underlying price was equal to "
            "or above the strike at expiration."
        )

    with col3:

        conditional_probability = (
            result["conditional_probability"]
        )

        conditional_text = (

            "N/A"

            if np.isnan(conditional_probability)

            else f"{conditional_probability:.2f}%"
        )

        st.metric(

            "P(Expire ITM | Touched ITM)",

            conditional_text
        )

        st.caption(
            "Probability of expiring ITM, "
            "given that the put entered ITM."
        )

    # =================================================
    # HISTORICAL STATISTICS TABLE
    # =================================================

    st.divider()

    st.markdown(
        "### Historical Statistics"
    )

    details = pd.DataFrame({

        "Event": [

            "Touched ITM",

            "Expired ITM",

            "Never touched ITM",

            "Touched ITM and recovered",

            "Expired ATM or OTM"
        ],

        "Occurrences": [

            result["touch_count"],

            result["expiration_count"],

            result["never_itm_count"],

            result["recovery_count"],

            result["expire_not_itm_count"]
        ],

        "Total Windows": [

            result["total_windows"]
        ] * 5,

        "Probability (%)": [

            result["touch_probability"],

            result["expiration_probability"],

            result["never_itm_probability"],

            result["recovery_probability"],

            result["expire_not_itm_probability"]
        ]
    })

    st.dataframe(

        details.style.format({

            "Occurrences": "{:,}",

            "Total Windows": "{:,}",

            "Probability (%)": "{:.2f}%"
        }),

        use_container_width=True,

        hide_index=True
    )

    # =================================================
    # PROBABILITY DISTRIBUTION
    # =================================================

    st.markdown(
        "### Probability Distribution"
    )

    distribution = pd.DataFrame({

        "Outcome": [

            "Never touched ITM",

            "Touched ITM and recovered",

            "Expired ITM"
        ],

        "Probability (%)": [

            result["never_itm_probability"],

            result["recovery_probability"],

            result["expiration_probability"]
        ]
    })

    st.bar_chart(

        distribution.set_index("Outcome"),

        use_container_width=True
    )

    # =================================================
    # DOWNLOAD PUT STATISTICS
    # =================================================

    put_csv = details.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        "Download Put Statistics as CSV",

        data=put_csv,

        file_name=(
            f"{result['ticker']}_"
            f"put_{result['days']}days_"
            f"{result['threshold_pct']:g}pct.csv"
        ),

        mime="text/csv"
    )

    # =================================================
    # STATISTICAL NOTES
    # =================================================

    st.divider()

    with st.expander(
        "Calculation methodology"
    ):

        st.markdown(
            """
            **Historical strike:**

            For each starting day, the strike is:

            `Strike[t] = Base[t] × (1 - Threshold / 100)`

            **Touch ITM:**

            The option enters ITM if the minimum LOW
            over the following trading days is strictly
            below the strike.

            **Expire ITM:**

            The option expires ITM if the closing price
            on the final trading day is strictly below
            the strike.

            **Historical probability:**

            Number of successful events divided by
            the total number of valid historical windows.

            **Important:**

            - Days are trading days, not calendar days.
            - Historical windows may overlap.
            - Historical frequencies are not guaranteed
              future probabilities.
            - Touching ITM does not necessarily result
              in early assignment.
            - Expiration ITM is not equivalent to a net
              loss, because the option premium is excluded.
            - Exact equality with the strike is ATM,
              not ITM.
            """
        )

else:

    st.info(
        "Enter Days and Threshold, then click "
        "Calculate Put Probability."
    )
