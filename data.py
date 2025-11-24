import pandas as pd
import os
import io
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "CSVS")

class DataManager:
    def __init__(self):
        self.refresh_data()

    def _normalize_col_name(self, name):
        """
        Standardizes column name for comparison:
        - Strip whitespace
        - Lowercase
        """
        return name.strip().lower()

    def _robust_numeric_conversion(self, series):
        """
        Converts a series to numeric, handling BR (1.000,00) and US (1,000.00) formats.
        """
        if pd.api.types.is_numeric_dtype(series):
            return series

        def parse_val(x):
            if isinstance(x, (int, float)):
                return x
            if pd.isna(x) or str(x).strip() == '':
                return 0.0

            s = str(x).strip()

            # Remove currency symbols or common garbage if needed (simple strip is usually enough for CSVs)
            # Heuristic for detecting format:
            if ',' in s and '.' in s:
                # If last occurrence of ',' is after last occurrence of '.', it's likely 1.000,00
                if s.rfind(',') > s.rfind('.'):
                    s = s.replace('.', '').replace(',', '.')
                else:
                    # Likely 1,000.00
                    s = s.replace(',', '')
            elif ',' in s:
                # Likely 10,00 (BR decimal) or 1,000 (US thousand - ambiguous, but in BR context usually decimal)
                # However, if it's just integers with comma, 1,000 is 1000. 1,00 is 1.
                # Safer assumption in BR context: ',' is decimal separator.
                s = s.replace(',', '.')

            try:
                return float(s)
            except ValueError:
                return 0.0

        return series.apply(parse_val)

    def load_csv_robust(self, filename, expected_mapping=None):
        """
        Loads a CSV with automatic separator detection, encoding handling, and column mapping.

        expected_mapping: dict { 'TargetCanonicalName': ['PossibleAlias1', 'PossibleAlias2'] }
                          OR just simple matching if None.
                          Actually, for simplicity, we will just use a list of 'Critical Columns'
                          we want to enforce PascalCase on if found.
        """
        path = os.path.join(DATA_DIR, filename)

        if not os.path.exists(path):
            print(f"WARNING: File {filename} not found. Creating empty DataFrame.")
            return pd.DataFrame()

        # Detect encoding and separator
        encodings = ['utf-8', 'latin-1', 'cp1252']
        separators = [';', ','] # Priority: try to sniff or just try reading

        df = None

        for encoding in encodings:
            try:
                # Read first few lines to sniff separator
                with open(path, 'r', encoding=encoding) as f:
                    header_line = f.readline()
                    if ';' in header_line:
                        sep = ';'
                    else:
                        sep = ',' # Default

                df = pd.read_csv(path, sep=sep, encoding=encoding)
                break # Success
            except UnicodeDecodeError:
                continue
            except Exception as e:
                print(f"Error reading {filename} with {encoding}: {e}")
                continue

        if df is None:
            print(f"CRITICAL: Failed to load {filename} with all attempted encodings.")
            return pd.DataFrame()

        # Normalize Columns
        # 1. Strip whitespace from all columns
        df.columns = [str(c).strip() for c in df.columns]

        # 2. Apply Mapping (Case Insensitive)
        # We want to ensure we have 'ReceitaReal' if the csv has 'receitareal'
        # We will iterate through the desired canonical names.

        if expected_mapping:
            # Create a map of current_lower -> current_actual
            current_map = {c.lower(): c for c in df.columns}

            for canonical, aliases in expected_mapping.items():
                found = False
                # Check if canonical already exists (exact match)
                if canonical in df.columns:
                    continue

                # Check if canonical exists (case insensitive)
                if canonical.lower() in current_map:
                    old_col = current_map[canonical.lower()]
                    df.rename(columns={old_col: canonical}, inplace=True)
                    found = True

                if not found and aliases:
                    for alias in aliases:
                        if alias.lower() in current_map:
                            old_col = current_map[alias.lower()]
                            df.rename(columns={old_col: canonical}, inplace=True)
                            break

        return df

    def refresh_data(self):
        # Define mappings for critical columns

        # Fatos
        map_fatos = {
            'Mes': ['Mês', 'Month'],
            'Ano': ['Year'],
            'ReceitaReal': ['VlFat', 'Faturamento', 'Receita'],
            'CustoReal': ['Custo'],
            'QtHrOrc': ['HorasOrcadas'],
            'QtHrReal': ['HorasReais'],
            'ReceitaOrc': ['Previsto', 'Meta'],
            'CustoOrc': ['CustoPrevisto']
        }
        self.df_fatos = self.load_csv_robust("Tb_GestorFin2_FATOS.csv", map_fatos)

        # Financeiro - Receber
        map_rec = {
            'VlRec': ['ValorRecebido', 'ValorPago', 'Valor'], # Context dependant, keep generic aliases minimal
            'VlOriginal': ['ValorOriginal', 'ValorTitulo'],
            'DtRec': ['DataRecebimento', 'DtBaixa'],
            'DtVencimento': ['DataVencimento', 'Vencimento'],
            'Quitado': ['Status', 'Pago']
        }
        self.df_receber = self.load_csv_robust("ContasReceber_CAIXA.csv", map_rec)

        # Financeiro - Pagar
        map_pag = {
            'VlPago': ['ValorPago', 'Valor'],
            'VlOriginal': ['ValorOriginal'],
            'DtPagamento': ['DataPagamento', 'DtBaixa'],
            'DtVencimento': ['DataVencimento', 'Vencimento'],
            'Quitado': ['Status', 'Pago']
        }
        self.df_pagar = self.load_csv_robust("ContasPagar_CAIXA.csv", map_pag)

        # Outros
        self.df_proj = self.load_csv_robust("tb_Proj.csv")
        self.df_consultores = self.load_csv_robust("tb_tec.csv")
        self.df_skills = self.load_csv_robust("tb_disciplina.csv")
        self.df_skills_link = self.load_csv_robust("tb_amarradisc.csv")

        # --- POST-PROCESSING ---

        # 1. FATOS
        # Ensure Numerics
        cols_num_fatos = ['ReceitaReal', 'CustoReal', 'QtHrOrc', 'QtHrReal', 'ReceitaOrc', 'CustoOrc']
        for col in cols_num_fatos:
            if col in self.df_fatos.columns:
                self.df_fatos[col] = self._robust_numeric_conversion(self.df_fatos[col])

        # Date
        if 'Mes' in self.df_fatos.columns and 'Ano' in self.df_fatos.columns:
            # Ensure Mes/Ano are valid integers
            self.df_fatos['Mes'] = pd.to_numeric(self.df_fatos['Mes'], errors='coerce').fillna(0).astype(int)
            self.df_fatos['Ano'] = pd.to_numeric(self.df_fatos['Ano'], errors='coerce').fillna(0).astype(int)

            # Construct Date
            def make_date(row):
                if row['Mes'] > 0 and row['Ano'] > 0:
                    return pd.Timestamp(year=row['Ano'], month=row['Mes'], day=1)
                return pd.NaT
            self.df_fatos['Data'] = self.df_fatos.apply(make_date, axis=1)
        else:
            self.df_fatos['Data'] = pd.NaT

        # 2. FINANCEIRO - RECEBER
        if 'VlRec' in self.df_receber.columns:
            self.df_receber['VlRec'] = self._robust_numeric_conversion(self.df_receber['VlRec'])
        if 'VlOriginal' in self.df_receber.columns:
            self.df_receber['VlOriginal'] = self._robust_numeric_conversion(self.df_receber['VlOriginal'])

        if 'DtRec' in self.df_receber.columns:
            self.df_receber['DtRec'] = pd.to_datetime(self.df_receber['DtRec'], dayfirst=True, errors='coerce')
        if 'DtVencimento' in self.df_receber.columns:
            self.df_receber['DtVencimento'] = pd.to_datetime(self.df_receber['DtVencimento'], dayfirst=True, errors='coerce')

        # 3. FINANCEIRO - PAGAR
        if 'VlPago' in self.df_pagar.columns:
            self.df_pagar['VlPago'] = self._robust_numeric_conversion(self.df_pagar['VlPago'])
        if 'VlOriginal' in self.df_pagar.columns:
            self.df_pagar['VlOriginal'] = self._robust_numeric_conversion(self.df_pagar['VlOriginal'])

        if 'DtPagamento' in self.df_pagar.columns:
            self.df_pagar['DtPagamento'] = pd.to_datetime(self.df_pagar['DtPagamento'], dayfirst=True, errors='coerce')
        if 'DtVencimento' in self.df_pagar.columns:
            self.df_pagar['DtVencimento'] = pd.to_datetime(self.df_pagar['DtVencimento'], dayfirst=True, errors='coerce')

    def get_faturamento_kpis(self):
        if self.df_fatos.empty:
             return {}

        # Check if columns exist
        req_cols = ['ReceitaReal', 'CustoReal', 'QtHrOrc', 'QtHrReal']
        if not all(col in self.df_fatos.columns for col in req_cols):
            return {}

        fat_real = self.df_fatos['ReceitaReal'].sum()
        custo_real = self.df_fatos['CustoReal'].sum()
        margem_real = fat_real - custo_real
        margem_perc = (margem_real / fat_real * 100) if fat_real != 0 else 0

        hr_orc = self.df_fatos['QtHrOrc'].sum()
        hr_real = self.df_fatos['QtHrReal'].sum()

        return {
            "faturamento_realizado": fat_real,
            "custo_realizado": custo_real,
            "margem_realizada": margem_real,
            "margem_percentual": margem_perc,
            "horas_orcadas": hr_orc,
            "horas_realizadas": hr_real
        }

    def get_faturamento_chart(self):
        if self.df_fatos.empty or 'Data' not in self.df_fatos.columns:
            return []

        req_cols = ['ReceitaOrc', 'ReceitaReal', 'CustoOrc', 'CustoReal']
        # Ensure cols exist (fill with 0 if not)
        for col in req_cols:
            if col not in self.df_fatos.columns:
                self.df_fatos[col] = 0.0

        df_grouped = self.df_fatos.groupby('Data')[req_cols].sum().reset_index()
        df_grouped = df_grouped.sort_values('Data')

        # Convert Data to ISO string for JSON serialization
        df_grouped['Data'] = df_grouped['Data'].dt.strftime('%Y-%m-%d')

        df_grouped['MargemOrc'] = df_grouped['ReceitaOrc'] - df_grouped['CustoOrc']
        df_grouped['MargemReal'] = df_grouped['ReceitaReal'] - df_grouped['CustoReal']

        return df_grouped.to_dict(orient='records')

    def get_financeiro_kpis(self):
        # Business Logic:
        # Realizado = Quitado == 'S'
        # Previsto = Quitado == 'N'

        # Robust Quitado check (strip/upper)
        def check_quitado(df, val):
            if df.empty or 'Quitado' not in df.columns:
                return pd.DataFrame()
            # Handle spaces and case
            return df[df['Quitado'].astype(str).str.strip().str.upper() == val]

        rec_real_df = check_quitado(self.df_receber, 'S')
        rec_prev_df = check_quitado(self.df_receber, 'N')

        pag_real_df = check_quitado(self.df_pagar, 'S')
        pag_prev_df = check_quitado(self.df_pagar, 'N')

        # For Realizado, we sum the actual paid amount (VlRec/VlPago)
        rec_realizado = rec_real_df['VlRec'].sum() if not rec_real_df.empty else 0.0
        # For Previsto, we sum the Original amount
        rec_previsto = rec_prev_df['VlOriginal'].sum() if not rec_prev_df.empty else 0.0

        pag_realizado = pag_real_df['VlPago'].sum() if not pag_real_df.empty else 0.0
        pag_previsto = pag_prev_df['VlOriginal'].sum() if not pag_prev_df.empty else 0.0

        resultado = rec_realizado - pag_realizado

        return {
            "receita_realizada": rec_realizado,
            "receita_prevista": rec_previsto,
            "despesa_realizada": pag_realizado,
            "despesa_prevista": pag_previsto,
            "resultado": resultado
        }

    def get_cash_flow(self):
        # Realized Cash Flow

        def get_subset(df, tipo, val_col, date_col):
            if df.empty or 'Quitado' not in df.columns or date_col not in df.columns or val_col not in df.columns:
                return pd.DataFrame(columns=['Data', 'Valor'])

            subset = df[df['Quitado'].astype(str).str.strip().str.upper() == 'S'].copy()
            subset = subset[[date_col, val_col]].rename(columns={date_col: 'Data', val_col: 'Valor'})
            return subset

        receitas = get_subset(self.df_receber, 'Receita', 'VlRec', 'DtRec')
        despesas = get_subset(self.df_pagar, 'Despesa', 'VlPago', 'DtPagamento')

        if receitas.empty and despesas.empty:
            return []

        # Aggregate by Day
        receitas['Data'] = pd.to_datetime(receitas['Data'])
        despesas['Data'] = pd.to_datetime(despesas['Data'])

        rec_daily = receitas.groupby('Data')['Valor'].sum()
        pag_daily = despesas.groupby('Data')['Valor'].sum().abs() # Always positive for display logic

        all_dates = sorted(list(set(rec_daily.index) | set(pag_daily.index)))

        result = []
        saldo_acc = 0.0
        for d in all_dates:
            if pd.isna(d): continue
            r = rec_daily.get(d, 0.0)
            p = pag_daily.get(d, 0.0)

            # Saldo calculation: Receita - Despesa
            saldo_acc += (r - p)

            result.append({
                "Data": d.strftime("%Y-%m-%d"),
                "Receita": r,
                "Despesa": p,
                "SaldoAcumulado": saldo_acc
            })

        return result

    def get_projetos_data(self):
        if self.df_proj.empty:
            return {"total_projetos": 0, "status_dist": {}}

        total = len(self.df_proj)

        status_dist = {}
        if 'StatusProj' in self.df_proj.columns:
            status_dist = self.df_proj['StatusProj'].value_counts().to_dict()
        elif 'Status' in self.df_proj.columns:
            status_dist = self.df_proj['Status'].value_counts().to_dict()

        return {
            "total_projetos": total,
            "status_dist": status_dist
        }

    def get_consultores_data(self):
        if self.df_consultores.empty:
            return {"total_consultores": 0}
        total = len(self.df_consultores)
        return {"total_consultores": total}

    def get_monthly_report_text(self):
        """
        Generates a compact string representation of monthly performance for the AI context.
        Format: YYYY-MM | Rec: X | Cust: Y | Mg: Z
        """
        if self.df_fatos.empty or 'Data' not in self.df_fatos.columns:
            return "No monthly data available."

        # Group by Date
        req_cols = ['ReceitaReal', 'CustoReal']
        for col in req_cols:
            if col not in self.df_fatos.columns:
                self.df_fatos[col] = 0.0

        monthly = self.df_fatos.groupby('Data')[req_cols].sum().reset_index().sort_values('Data')

        lines = []
        for _, row in monthly.iterrows():
            if pd.isna(row['Data']): continue
            date_str = row['Data'].strftime('%Y-%m')
            rec = row['ReceitaReal']
            cust = row['CustoReal']
            mg = rec - cust
            lines.append(f"{date_str} | Rec: {rec:.0f} | Cust: {cust:.0f} | Mg: {mg:.0f}")

        return "\n".join(lines)

    def get_financeiro_report_text(self):
        """Summarizes Accounts Receivable/Payable by month and status."""
        lines = ["--- Financeiro ---"]

        def summarize(df, name, date_col, val_col):
            if df.empty or date_col not in df.columns or val_col not in df.columns or 'Quitado' not in df.columns:
                return []

            # Ensure date format
            df['YearMonth'] = df[date_col].dt.to_period('M').astype(str)
            grouped = df.groupby(['YearMonth', 'Quitado'])[val_col].sum().reset_index()

            summary = []
            for _, row in grouped.iterrows():
                summary.append(f"{name} | {row['YearMonth']} | Quitado: {row['Quitado']} | Total: {row[val_col]:.2f}")
            return summary

        lines.extend(summarize(self.df_receber, "Receber", 'DtVencimento', 'VlOriginal'))
        lines.extend(summarize(self.df_pagar, "Pagar", 'DtVencimento', 'VlOriginal'))

        return "\n".join(lines) if len(lines) > 1 else "No detailed financial data."

    def get_projects_report_text(self):
        """Lists active projects and key metrics."""
        if self.df_proj.empty:
            return "No projects data."

        lines = ["--- Projetos ---"]
        cols = [c for c in ['DescProj', 'StatusProj', 'Status', 'Cliente', 'VlTTProj'] if c in self.df_proj.columns]

        # Limit to top 20 to avoid token overflow
        for _, row in self.df_proj[cols].head(20).iterrows():
            info = [f"{c}: {row[c]}" for c in cols]
            lines.append(" | ".join(info))

        return "\n".join(lines)

    def get_consultants_report_text(self):
        """Lists consultants overview."""
        if self.df_consultores.empty:
            return "No consultants data."

        lines = ["--- Consultores ---"]
        # Assuming 'Nome' or similar exists
        name_col = next((c for c in self.df_consultores.columns if 'nome' in c.lower()), None)

        if name_col:
            names = self.df_consultores[name_col].head(30).tolist()
            lines.append(f"Consultores ({len(self.df_consultores)} total): {', '.join(str(n) for n in names)}")
        else:
             lines.append(f"Total Consultores: {len(self.df_consultores)}")

        return "\n".join(lines)

data_manager = DataManager()
