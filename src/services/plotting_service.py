from __future__ import annotations

import pandas as pd
import plotly.express as px


class PlottingService:
    def auto_plot(self, df: pd.DataFrame):
        if df.empty or len(df.columns) < 1:
            return None
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric_cols) >= 2:
            return px.scatter(df, x=numeric_cols[0], y=numeric_cols[1], title='Auto-generated scatter plot')
        if len(numeric_cols) == 1:
            return px.histogram(df, x=numeric_cols[0], title='Auto-generated histogram')
        first_col = df.columns[0]
        counts = df[first_col].astype(str).value_counts().head(20).reset_index()
        counts.columns = [first_col, 'count']
        return px.bar(counts, x=first_col, y='count', title='Top values')
