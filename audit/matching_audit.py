"""Read-only audit of existing accident/VDS matching; writes evidence under audit/.

Does not rerun or modify the original notebooks/data. Daily VDS checks are samples;
merged-data counts and archived preprocessed-accident checks cover all rows.
"""
from pathlib import Path
import json
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "local"
KEY = ['사고일자', '사고시간', '노선명', '이정', '방향']


def state(up, down):
    if pd.isna(up) or pd.isna(down) or up <= 0 or down <= 0:
        return None
    return ('FF' if down >= 80 else 'BQ') if up >= 80 else ('BN' if down >= 80 else 'CT')


def main():
    OUT.mkdir(exist_ok=True)
    sys.stdout.reconfigure(encoding='utf-8')
    m = pd.read_csv(ROOT / 'merged_data.csv', encoding='cp949')
    m['audit_row'] = np.arange(len(m))
    dt = pd.to_datetime(m['사고일자'].astype(str) + ' ' + m['사고시간'], format='%Y%m%d %H:%M')
    m['crash_datetime'] = dt
    m['ceil_datetime'] = dt.dt.ceil('15min')
    m['floor_datetime'] = dt.dt.floor('15min')
    m['original_lookup_datetime'] = dt.dt.normalize() + (m['ceil_datetime'] - m['ceil_datetime'].dt.normalize())
    m['non_boundary'] = m['ceil_datetime'].gt(dt)
    m['date_rollover_bug'] = m['ceil_datetime'].dt.date.ne(dt.dt.date)
    m['year'] = dt.dt.year
    zones = []
    inputs = []
    for year in (2017, 2018, 2019):
        z = pd.read_csv(ROOT / f'data/ETC_VDS존_1일_1일_{year}1231.txt', encoding='cp949')
        z['year'] = year
        assert not z['VDS_ID'].duplicated().any()
        zones.append(z)
        with zipfile.ZipFile(ROOT / f'data/{year}년 전처리 중 데이터.zip') as arc:
            with arc.open(f'acc_{year}.csv') as stream:
                a = pd.read_csv(stream, encoding='cp949')
        adt = pd.to_datetime(a['사고일자'].astype(str) + ' ' + a['사고시간'], format='mixed')
        inputs.append({
            'year': year, 'rows': len(a),
            'saved_time_equals_ceil': int(a['사고시간_15'].eq(adt.dt.ceil('15min').dt.strftime('%H:%M')).sum()),
            'non_boundary_rows': int(adt.ne(adt.dt.ceil('15min')).sum()),
            'rollover_rows': int(adt.dt.date.ne(adt.dt.ceil('15min').dt.date).sum()),
            'zone_E_rows': int(z['기점종점방향구분코드'].eq('E').sum()),
            'zone_S_rows': int(z['기점종점방향구분코드'].eq('S').sum()),
            'zone_S_start_less_than_end': int((z['기점종점방향구분코드'].eq('S') & z['VDS존시작이정'].lt(z['VDS존종료이정'])).sum()),
        })
    zall = pd.concat(zones, ignore_index=True)
    m = m.merge(zall[['year', 'VDS_ID', '기점종점방향구분코드']], on=['year', 'VDS_ID'], validate='many_to_one', how='left')
    summary = {
        'scope': 'All merged_data rows and all archived acc_YYYY.csv rows; sampled raw daily files only.',
        'merged_rows': len(m),
        'exact_duplicate_excess_rows': int(pd.read_csv(ROOT / 'merged_data.csv', encoding='cp949').duplicated().sum()),
        'accident_key_duplicate_excess_rows': int(m.duplicated(KEY).sum()),
        'non_boundary_rows': int(m['non_boundary'].sum()),
        'same_day_future_label_rows': int((m['non_boundary'] & ~m['date_rollover_bug']).sum()),
        'date_rollover_rows': int(m['date_rollover_bug'].sum()),
        'direction_counts': m['기점종점방향구분코드'].value_counts(dropna=False).to_dict(),
        'year_counts': m.groupby('year').agg(rows=('audit_row', 'size'), non_boundary=('non_boundary', 'sum'), rollover=('date_rollover_bug', 'sum')).reset_index().to_dict('records'),
        'archived_inputs': inputs,
        'gyeongbu_direction_counts': m[m['노선명'].eq('경부선')].groupby(['방향', '기점종점방향구분코드']).size().rename('rows').reset_index().to_dict('records'),
    }
    m[KEY + ['audit_row', 'VDS_ID', 'segment_id', 'speed_up', 'speed_down', 'traffic_state', '기점종점방향구분코드', 'crash_datetime', 'original_lookup_datetime', 'ceil_datetime', 'floor_datetime', 'non_boundary', 'date_rollover_bug']].to_csv(OUT / 'matched_row_checks.csv', index=False, encoding='utf-8-sig')
    m[m['date_rollover_bug']].to_csv(OUT / 'midnight_mismatches.csv', index=False, encoding='utf-8-sig')

    # Index only the first record of each daily file; this does not audit full-day completeness.
    daily = {}
    for year in (2017, 2018, 2019):
        for p in sorted((ROOT / f'vds_data/{year}').glob('*.csv')):
            with p.open(encoding='cp949') as stream:
                header = stream.readline().strip().split('|')
                first = stream.readline().strip().split('|')
            if first:
                day = int(first[header.index('기준일')])
                daily.setdefault(day, []).append(p)
    summary['daily_file_first_date_counts'] = {str(year): sum(str(d).startswith(str(year)) for d in daily) for year in (2017, 2018, 2019)}

    # Check first-day cases and the first retained midnight-crossing case in each year.
    sample_days = set()
    for year in (2017, 2018, 2019):
        sample_days.add(year * 10000 + 101)
        midnight = m[m['year'].eq(year) & m['date_rollover_bug']].iloc[0]
        sample_days.add(int(midnight['사고일자']))
        sample_days.add(int(midnight['ceil_datetime'].strftime('%Y%m%d')))
    selected = m[m['사고일자'].isin(sample_days)].copy()
    needed_ids = set(selected['segment_id'].str.split('_').explode())
    raw_parts = []
    for day in sorted(sample_days):
        for p in daily.get(day, []):
            raw = pd.read_csv(p, sep='|', encoding='cp949', usecols=['기준일', '기준시', 'VDS_ID', '평균속도', '교통량'])
            raw_parts.append(raw[raw['VDS_ID'].isin(needed_ids)])
            print(f'Checked raw day {day}: {p.name}', flush=True)
    raw = pd.concat(raw_parts, ignore_index=True)
    raw['lookup_datetime'] = pd.to_datetime(raw['기준일'].astype(str) + raw['기준시'].astype(str).str.zfill(4), format='%Y%m%d%H%M')
    raw = raw.drop_duplicates()
    duplicate_keys = int(raw.duplicated(['lookup_datetime', 'VDS_ID'], keep=False).sum())
    summary['sample_raw_duplicate_key_rows'] = duplicate_keys
    lookup = raw.groupby(['lookup_datetime', 'VDS_ID'])['평균속도'].apply(list).to_dict()
    checks = []
    for _, r in selected.iterrows():
        up_id, down_id = r['segment_id'].split('_')
        record = {k: r[k] for k in ['audit_row'] + KEY + ['segment_id', 'speed_up', 'speed_down', 'traffic_state', 'date_rollover_bug']}
        for label, col in [('saved_rule', 'original_lookup_datetime'), ('floor', 'floor_datetime'), ('correct_ceil', 'ceil_datetime')]:
            t = r[col]
            ups, downs = lookup.get((t, up_id), []), lookup.get((t, down_id), [])
            record[label + '_time'] = str(t)
            record[label + '_raw_up'] = ups
            record[label + '_raw_down'] = downs
            record[label + '_matches_saved_speeds'] = any(np.isclose(u, r['speed_up']) for u in ups) and any(np.isclose(d, r['speed_down']) for d in downs)
            record[label + '_state'] = state(ups[0], downs[0]) if len(ups) == len(downs) == 1 else None
        checks.append(record)
    checked = pd.DataFrame(checks)
    checked.to_csv(OUT / 'raw_sample_checks.csv', index=False, encoding='utf-8-sig')
    summary['sample_rows'] = len(checked)
    summary['sample_saved_rule_matches'] = int(checked['saved_rule_matches_saved_speeds'].sum())
    summary['sample_floor_matches_saved_speeds'] = int(checked['floor_matches_saved_speeds'].sum())
    summary['sample_state_changes_ceil_to_floor'] = int((checked['floor_state'].notna() & checked['floor_state'].ne(checked['traffic_state'])).sum())
    (OUT / 'matching_audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(checked[checked['date_rollover_bug']].to_string(index=False))


if __name__ == '__main__':
    main()
