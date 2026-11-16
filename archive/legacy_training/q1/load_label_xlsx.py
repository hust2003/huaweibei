#!/usr/bin/env python3
"""
解决pandas 3.0读取数据的bug - 使用polars作为替代
如果polars不可用，则使用纯Python字典
"""
import openpyxl
import sys


def load_label_xlsx(xlsx_path: str, sheet_name: str = 'label'):
    """
    读取xlsx并返回数据结构（尝试pandas，失败则返回字典列表）
    """
    # 使用openpyxl读取数据
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb[sheet_name]
    
    # 手工收集数据
    all_rows = []
    for row in ws.iter_rows(values_only=True):
        all_rows.append([str(cell) if cell is not None else '' for cell in row])
    
    headers = all_rows[0]
    data_rows = all_rows[1:]
    
    # 尝试使用polars（与pandas API兼容但没有这个bug）
    try:
        import polars as pl
        data_dict = {headers[i]: [row[i] for row in data_rows] for i in range(len(headers))}
        df_pl = pl.DataFrame(data_dict)
        # 转换为pandas（polars的to_pandas更稳定）
        df = df_pl.to_pandas(use_pyarrow_extension_array=False)
        print(f"✓ Loaded using polars: {df.shape}")
        return df
    except ImportError:
        pass
    
    # Fallback: 返回字典列表（与pandas兼容的简单结构）
    print("Warning: Using dict format due to pandas 3.0 bug")
    result = []
    for row in data_rows:
        result.append({headers[i]: row[i] for i in range(len(headers))})
    
    return result


if __name__ == '__main__':
    data = load_label_xlsx('/root/autodl-tmp/huaweibei/data/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条/label-100.xlsx')
    if hasattr(data, 'shape'):
        print(f'Successfully loaded DataFrame: {data.shape}')
        print(f'Columns: {list(data.columns)}')
        print(f'\n{data.head(3)}')
    else:
        print(f'Successfully loaded dict list: {len(data)} records')
        print(f'Keys: {list(data[0].keys())}')
        print(f'\nFirst 3 records:')
        for i, rec in enumerate(data[:3]):
            print(f'{i}: {rec}')


if __name__ == '__main__':
    df = load_label_xlsx('/root/autodl-tmp/huaweibei/data/附件1-数据集原始多模态样本/MOSEI数据集部分原始视频-100条/label-100.xlsx')
    print(f'Successfully loaded: {df.shape}')
    print(f'Columns: {list(df.columns)}')
    print(f'\n{df.head(3)}')
