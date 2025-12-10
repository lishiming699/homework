import numpy as np
import pandas as pd
from scipy.linalg import eig, inv

# ---------------------------------------------------------
# 1. 数据录入 (根据作业图片整理)
# ---------------------------------------------------------
# X组: Weight, Waist, Pulse
# Y组: Chinups, Situps, Jumps
data = [
    [191, 36, 50, 5, 162, 60],
    [189, 37, 52, 2, 110, 60],
    [193, 38, 58, 12, 101, 101],
    [162, 35, 62, 12, 105, 37],
    [189, 35, 46, 13, 155, 58],
    [182, 36, 56, 4, 101, 42],
    [211, 38, 56, 8, 101, 38],
    [167, 34, 60, 6, 125, 40],
    [176, 31, 74, 15, 200, 40],
    [154, 33, 56, 17, 251, 50],
    [169, 34, 50, 17, 120, 38],
    [166, 33, 52, 13, 210, 115],
    [154, 34, 64, 14, 215, 105],
    [247, 46, 50, 1, 50, 50],
    [193, 36, 46, 6, 70, 31],
    [202, 37, 62, 12, 210, 120],
    [176, 37, 54, 4, 60, 25],
    [157, 32, 52, 11, 230, 80],
    [156, 33, 54, 15, 225, 73],
    [138, 33, 68, 2, 110, 43]
]

columns = ['Weight', 'Waist', 'Pulse', 'Chinups', 'Situps', 'Jumps']
df = pd.DataFrame(data, columns=columns)

# 分割变量
X = df[['Weight', 'Waist', 'Pulse']]
Y = df[['Chinups', 'Situps', 'Jumps']]

# ---------------------------------------------------------
# 2. 定义典型相关分析求解函数 (适用于 Q1-Q10 及 Q11)
# ---------------------------------------------------------
def run_cca_analysis(X_df, Y_df, title="原始数据分析"):
    n = len(X_df)
    print(f"\n{'='*20} {title} {'='*20}")
    
    # --- (1) 计算协方差矩阵 ---
    # bias=False 代表除以 n-1 (样本协方差)
    S_xx = np.cov(X_df, rowvar=False) 
    S_yy = np.cov(Y_df, rowvar=False)
    # 计算 X 和 Y 的协方差矩阵 (需要拼接后计算)
    full_cov = np.cov(pd.concat([X_df, Y_df], axis=1), rowvar=False)
    S_xy = full_cov[:3, 3:] # 上右上角块
    S_yx = S_xy.T           # 左下角块
    
    print("\n(1) 协方差矩阵 S_xx:\n", np.round(S_xx, 4))
    print("(1) 协方差矩阵 S_yy:\n", np.round(S_yy, 4))
    print("(1) 协方差矩阵 S_xy:\n", np.round(S_xy, 4))
    
    # --- (1) 补充：计算相关系数矩阵 ---
    # 将 X 和 Y 拼在一起计算总的相关矩阵，然后切片
    full_df = pd.concat([X_df, Y_df], axis=1)
    R_matrix = full_df.corr() # pandas 的 corr() 默认计算 Pearson 相关系数
    
    R_xx = R_matrix.iloc[:3, :3]  # 左上角：X组内部相关
    R_yy = R_matrix.iloc[3:, 3:]  # 右下角：Y组内部相关
    R_xy = R_matrix.iloc[:3, 3:]  # 右上角：X组与Y组的相关
    
    print("-" * 30)
    print("(1) 相关系数矩阵 R_xx (X组内部):\n", np.round(R_xx, 4))
    print("(1) 相关系数矩阵 R_yy (Y组内部):\n", np.round(R_yy, 4))
    print("(1) 相关系数矩阵 R_xy (X组与Y组):\n", np.round(R_xy, 4))
    print("-" * 30)
    
    # --- (2) & (3) 计算矩阵 M1, M2 及其特征值 ---
    S_xx_inv = inv(S_xx)
    S_yy_inv = inv(S_yy)
    
    M1 = S_xx_inv @ S_xy @ S_yy_inv @ S_yx
    M2 = S_yy_inv @ S_yx @ S_xx_inv @ S_xy
    
    print("\n(2) 矩阵 M1 (Sxx^-1 Sxy Syy^-1 Syx):\n", np.round(M1, 4))
    
    #求解 M1 的特征值和特征向量 (对应 X 的系数 a)
    # eig 返回的特征值可能是复数，取实部
    eig_vals_x, eig_vecs_x = eig(M1)
    eig_vals_x = np.real(eig_vals_x)
    eig_vecs_x = np.real(eig_vecs_x)
    
    # 排序 (从大到小)
    idx = np.argsort(eig_vals_x)[::-1]
    eig_vals_x = eig_vals_x[idx]
    eig_vecs_x = eig_vecs_x[:, idx]
    
    # 典型相关系数 (特征值的平方根)
    cca_corrs = np.sqrt(eig_vals_x)
    
    print("(2) M1 的特征值:", np.round(eig_vals_x, 4))
    print("(2) M1 的单位特征向量 (列向量):\n", np.round(eig_vecs_x, 4))
    
    # 求解 M2 (对应 Y 的系数 b)
    # 虽然数学上 b 可以通过 a 推导，但直接算 eig 验证更直观
    eig_vals_y, eig_vecs_y = eig(M2)
    eig_vals_y = np.real(eig_vals_y)
    eig_vecs_y = np.real(eig_vecs_y)
    
    # 排序
    idx_y = np.argsort(eig_vals_y)[::-1]
    eig_vecs_y = eig_vecs_y[:, idx_y]
    
    print("\n(3) 矩阵 M2:\n", np.round(M2, 4))
    print("(3) M2 的特征值:", np.round(eig_vals_y[idx_y], 4))
    print("(3) M2 的单位特征向量 (列向量):\n", np.round(eig_vecs_y, 4))
    
    # --- 调整系数标准化 ---
    # 注意：numpy 的 eig 得到的向量是模为1 (v'v=1)，但CCA通常要求典型变量方差为1 (a'Sxx a = 1)
    # 我们需要进行缩放
    A_coeffs = []
    B_coeffs = []
    
    for i in range(3):
        # 调整 a
        a = eig_vecs_x[:, i]
        scale_a = np.sqrt(a.T @ S_xx @ a)
        a_normalized = a / scale_a
        A_coeffs.append(a_normalized)
        
        # 调整 b
        b = eig_vecs_y[:, i]
        scale_b = np.sqrt(b.T @ S_yy @ b)
        b_normalized = b / scale_b
        
        # 修正 b 的方向：确保 corr(V, W) 为正
        V_temp = X_df @ a_normalized
        W_temp = Y_df @ b_normalized
        if np.corrcoef(V_temp, W_temp)[0,1] < 0:
            b_normalized = -b_normalized
            
        B_coeffs.append(b_normalized)

    A_coeffs = np.array(A_coeffs).T
    B_coeffs = np.array(B_coeffs).T

    # --- (4) & (5) 写出典型变量表达式 ---
    print("\n(4)-(5) 典型变量表达式系数 (a_i, b_i):")
    print("典型相关系数 (Canonical Correlation):", np.round(cca_corrs, 4))
    
    for i in range(3):
        print(f"第 {i+1} 对:")
        print(f"  v{i+1} = {A_coeffs[0,i]:.4f}*x1 + {A_coeffs[1,i]:.4f}*x2 + {A_coeffs[2,i]:.4f}*x3")
        print(f"  w{i+1} = {B_coeffs[0,i]:.4f}*y1 + {B_coeffs[1,i]:.4f}*y2 + {B_coeffs[2,i]:.4f}*y3")
        print(f"  Corr(v{i+1}, w{i+1}) = {cca_corrs[i]:.4f}")

    # 计算典型变量值 (Scores)
    V = X_df @ A_coeffs
    W = Y_df @ B_coeffs
    
    # --- (6) - (9) 载荷分析与方差提取 ---
    # 定义辅助函数计算相关矩阵和提取方差
    def analyze_loadings(Scores, Original_Vars, set_name_score, set_name_orig):
        # 计算相关系数矩阵 (Loadings)
        # Scores: n x 3, Original: n x 3
        corrs = np.corrcoef(Scores, Original_Vars, rowvar=False)[:3, 3:]
        
        # 提取方差 (Prop of Variance) = sum(loading^2) / number_of_vars
        sq_loadings = corrs ** 2
        extracted_var = np.mean(sq_loadings, axis=1) # 对每一对典型变量
        cum_extracted = np.cumsum(extracted_var)
        
        print(f"\n分析: {set_name_score} 与 {set_name_orig} 的相关系数矩阵 (Loadings):")
        print(np.round(corrs, 4))
        print(f"{set_name_score} 从 {set_name_orig} 提取的信息量 (Variance Extracted):", np.round(extracted_var, 4))
        print(f"累计提取信息量:", np.round(cum_extracted, 4))
        return extracted_var

    # (6) V 与 X
    var_V_from_X = analyze_loadings(V, X_df, "典型变量V", "第一组变量X")
    
    # (7) W 与 Y
    var_W_from_Y = analyze_loadings(W, Y_df, "典型变量W", "第二组变量Y")
    
    # (8) V 与 Y (Cross-loadings)
    analyze_loadings(V, Y_df, "典型变量V", "第二组变量Y")
    
    # (9) W 与 X (Cross-loadings)
    analyze_loadings(W, X_df, "典型变量W", "第一组变量X")
    
    # --- (10) 冗余度分析 (Redundancy) ---
    # Rd(V|Y) = (V从X提取的方差) * (典型相关系数^2)
    # 注意题目公式定义：冗余度 = 平均平方Loading * 典型相关系数^2
    
    Rd_v = var_V_from_X * (cca_corrs ** 2)
    Rd_w = var_W_from_Y * (cca_corrs ** 2)
    
    print("\n(10) 冗余度分析:")
    print("第一组典型变量冗余度 Rv:", np.round(Rd_v, 4))
    print("第二组典型变量冗余度 Rw:", np.round(Rd_w, 4))

# ---------------------------------------------------------
# 执行分析
# ---------------------------------------------------------

# 问题 (1) - (10): 原始数据
run_cca_analysis(X, Y, title="原始数据 CCA 分析")

# 问题 (11): 标准化数据重复分析
# 标准化处理: (x - mean) / std
X_std = (X - X.mean()) / X.std()
Y_std = (Y - Y.mean()) / Y.std()

run_cca_analysis(X_std, Y_std, title="标准化数据 (Q11) CCA 分析")