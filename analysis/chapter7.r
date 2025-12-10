# 1. 数据录入
raw_data <- data.frame(
  year = 1951:1979,
  x1 = c(0.58, 0.40, 0.55, 0.40, 0.48, 0.41, 0.65, 0.45, 0.39, 0.34, 
         0.42, 0.52, 0.46, 0.48, 0.53, 0.65, 0.66, 0.53, 0.56, 0.45, 
         0.34, 0.41, 0.53, 0.48, 0.30, 0.42, 0.52, 0.36, 0.43),
  x2 = c(82.0, 83.0, 85.0, 85.0, 88.0, 82.0, 80.0, 82.0, 81.0, 85.0, 
         84.0, 86.0, 88.0, 83.0, 84.0, 81.0, 83.0, 80.0, 85.0, 83.0, 
         80.0, 79.0, 83.0, 84.0, 85.0, 81.0, 81.0, 82.0, 84.0),
  x3 = c(44.0, 18.0, 36.0, 36.0, 49.0, 35.0, 29.0, 32.0, 27.0, 28.0, 
         38.0, 38.0, 25.0, 46.0, 41.0, 31.0, 38.0, 42.0, 18.0, 37.0, 
         42.0, 38.0, 23.0, 19.0, 27.0, 21.0, 38.0, 34.0, 34.0),
  x4 = c(40.6, 43.0, 30.7, 40.7, 43.0, 78.6, 33.2, 33.1, 46.5, 41.7, 
         20.4, 0.2, 56.7, 13.6, 32.3, 28.9, 46.6, 93.1, 16.3, 23.9, 
         26.3, 40.8, 61.3, 23.2, 17.5, 52.2, 45.8, 34.9, 60.5),
  species = c(1, 2, 2, 2, 2, 3, 1, 3, 3, 3, 3, 1, 2, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 2, 2, NA, NA, NA, NA) # NA代表待分类
)

# 分离已知分类数据 (训练集) 和 待分类数据 (测试集)
train_data <- na.omit(raw_data)
test_data <- raw_data[is.na(raw_data$species), ]
X_train <- train_data[, 2:5] # 提取变量列
X_test <- test_data[, 2:5]
groups <- factor(train_data$species) # 转换为因子

dev.off()  # 关闭当前画板，直到提示 null device
# 然后重新运行你的绘图代码
par(mfrow = c(2, 2)) # 设置画图区域 2x2
vars <- c("x1", "x2", "x3", "x4")

for (v in vars) {
  # 画QQ图
  qqnorm(train_data[[v]], main = paste("Q-Q Plot for", v))
  qqline(train_data[[v]], col = "red")
  
  # Shapiro-Wilk 检验
  test_res <- shapiro.test(train_data[[v]])
  cat("变量", v, "的 Shapiro-Wilk 检验 P值:", test_res$p.value, "\n")
}
par(mfrow = c(1, 1)) # 恢复画图区域
dev.off()  # 关闭当前画板，直到提示 null device

###2
# 按组分割数据
group_split <- split(X_train, groups)

# 计算均值向量
mean_vectors <- lapply(group_split, colMeans)
print("各组均值向量:")
print(mean_vectors)

# 计算协方差矩阵
cov_matrices <- lapply(group_split, cov)
print("各组协方差矩阵:")
print(cov_matrices)



###3
manova_res <- manova(as.matrix(X_train) ~ groups)
summary(manova_res, test = "Wilks")



###4
if(!require(biotools)) install.packages("biotools")
library(biotools)

box_m <- boxM(X_train, groups)
print(box_m)



###5
# 计算合并协方差矩阵 (Pooled Covariance Matrix)
n <- nrow(X_train)
K <- length(unique(groups))
n_k <- table(groups)

# 手动计算合并协方差矩阵 Sigma_pooled
Sigma_pooled <- ( (n_k[1]-1)*cov_matrices[[1]] + 
                  (n_k[2]-1)*cov_matrices[[2]] + 
                  (n_k[3]-1)*cov_matrices[[3]] ) / (n - K)

print("合并协方差矩阵:")
print(Sigma_pooled)

# 计算三个总体之间的马氏距离
# D(i,j) = (Xi - Xj)' * Sigma_inv * (Xi - Xj)
Sigma_inv <- solve(Sigma_pooled)
means_matrix <- do.call(rbind, mean_vectors)
dist_matrix <- matrix(0, nrow=3, ncol=3)

for(i in 1:3){
  for(j in 1:3){
    diff <- means_matrix[i,] - means_matrix[j,]
    dist_matrix[i,j] <- t(diff) %*% Sigma_inv %*% diff
  }
}
print("三个总体之间的马氏距离矩阵:")
print(dist_matrix)



###6
# 定义欧氏距离函数
euclidean_dist <- function(x, mean_vec) {
  sum((x - mean_vec)^2)
}

# 对测试集进行判别
pred_euclid <- apply(X_test, 1, function(sample) {
  dists <- sapply(mean_vectors, function(m) euclidean_dist(sample, m))
  which.min(dists) # 返回距离最小的组
})

cat("欧式距离判别结果 (1976-1979):", pred_euclid, "\n")



###7
# 定义马氏距离函数
mahalanobis_dist <- function(x, mean_vec, cov_inv) {
  diff <- as.numeric(x - mean_vec)
  t(diff) %*% cov_inv %*% diff
}

# 对测试集进行判别
pred_mahal <- apply(X_test, 1, function(sample) {
  dists <- sapply(mean_vectors, function(m) mahalanobis_dist(sample, m, Sigma_inv))
  which.min(dists)
})

cat("马氏距离判别结果 (1976-1979):", pred_mahal, "\n")



###8
priors <- c(0.25, 0.30, 0.45)

pred_bayes_mahal <- apply(X_test, 1, function(sample) {
  # 计算调整后的距离: D^2 - 2*ln(prior)
  scores <- sapply(1:3, function(k) {
    d2 <- mahalanobis_dist(sample, mean_vectors[[k]], Sigma_inv)
    d2 - 2 * log(priors[k])
  })
  which.min(scores)
})

cat("Bayes马氏距离判别结果 (1976-1979):", pred_bayes_mahal, "\n")



###9
# 计算系数向量 W_k = Sigma_inv * Mean_k
# 计算常数项 C_k = -0.5 * Mean_k' * Sigma_inv * Mean_k

coefs <- list()
constants <- list()

for(k in 1:3){
  mk <- as.numeric(mean_vectors[[k]])
  wk <- Sigma_inv %*% mk
  ck <- -0.5 * t(mk) %*% Sigma_inv %*% mk
  
  coefs[[k]] <- wk
  constants[[k]] <- ck
  
  cat(sprintf("第 %d 类的线性判别函数: \n l_%d(X) = %.4f*X1 + %.4f*X2 + %.4f*X3 + %.4f*X4 + (%.4f) \n", 
              k, k, wk[1], wk[2], wk[3], wk[4], ck))
}



###10
# 合并所有数据进行计算 (去除最后一列原始分类，仅用于代入计算)
all_X <- rbind(X_train, X_test) 

# 计算函数值
lda_scores <- matrix(0, nrow=nrow(all_X), ncol=3)
for(i in 1:nrow(all_X)){
  x_vec <- as.numeric(all_X[i,])
  for(k in 1:3){
    lda_scores[i,k] <- t(coefs[[k]]) %*% x_vec + constants[[k]]
  }
}

# 分类：取函数值最大的类别
predicted_class <- apply(lda_scores, 1, which.max)

# 输出结果表
result_table <- data.frame(Year = raw_data$year, 
                           Original = raw_data$species, 
                           Predicted = predicted_class,
                           Score_1 = lda_scores[,1],
                           Score_2 = lda_scores[,2],
                           Score_3 = lda_scores[,3])
print(head(result_table)) # 仅展示前几行
print(tail(result_table)) # 展示后几行（包含待分类样本）



###11
# 这一步其实就是在第(10)步的分数上加上 ln(prior)
lda_scores_bayes <- matrix(0, nrow=nrow(all_X), ncol=3)
for(i in 1:nrow(all_X)){
  for(k in 1:3){
    lda_scores_bayes[i,k] <- lda_scores[i,k] + log(priors[k])
  }
}

predicted_class_bayes <- apply(lda_scores_bayes, 1, which.max)
cat("广义线性判别结果 (部分):", tail(predicted_class_bayes, 4), "\n")


###12
gen_dist_matrix <- matrix(0, nrow=3, ncol=3)
for(i in 1:3){
  for(j in 1:3){
    # 这里计算的是两组均值之间的广义距离，按题目公式
    diff <- means_matrix[i,] - means_matrix[j,]
    base_dist <- t(diff) %*% Sigma_inv %*% diff
    gen_dist_matrix[i,j] <- base_dist - 2 * log(priors[i])
  }
}
print("三个总体之间的广义马氏距离矩阵:")
print(gen_dist_matrix)



###13&14
# 对所有数据进行 PCA (使用相关矩阵或协方差矩阵，通常要做标准化)
# 这里使用 princomp，基于相关矩阵 cor=TRUE
pca_res <- princomp(all_X, cor = TRUE)

# 查看贡献率
summary(pca_res)

# 获取得分
scores <- pca_res$scores

# (13) 仅基于第一主成分 (Comp.1)
# 简单的做法是看测试样本在 Comp.1 轴上离哪个中心的 Comp.1 均值最近
train_indices <- 1:25
test_indices <- 26:29

# 计算训练集各组在 Comp.1 上的均值
comp1_means <- tapply(scores[train_indices, 1], groups, mean)

# 判别测试样本
pred_pca1 <- sapply(test_indices, function(idx) {
  val <- scores[idx, 1]
  which.min(abs(val - comp1_means))
})
cat("基于第一主成分的判别:", pred_pca1, "\n")

# (14) 基于前两个主成分 (Comp.1, Comp.2) 欧氏距离
comp12_means <- matrix(0, nrow=3, ncol=2)
for(k in 1:3){
  comp12_means[k,] <- colMeans(scores[train_indices,][groups == k, 1:2])
}

pred_pca2 <- sapply(test_indices, function(idx) {
  pt <- scores[idx, 1:2]
  dists <- apply(comp12_means, 1, function(m) sum((pt - m)^2))
  which.min(dists)
})
cat("基于前两主成分的判别:", pred_pca2, "\n")



###15&16
# 1. 修正后的计算函数 (加入了 drop=FALSE)
calc_det_B <- function(vars_idx, data, grps) {
  if (length(vars_idx) == 0) return(0)
  
  # 提取子集，确保即使只有1列也保持为数据框
  sub_data <- data[, vars_idx, drop=FALSE]
  
  # 全局均值
  grand_mean <- colMeans(sub_data)
  
  # 组均值 (关键修改：drop=FALSE 防止变成向量)
  grp_means <- aggregate(sub_data, list(grps), mean)[, -1, drop=FALSE]
  
  # 组频数
  ns <- table(grps)
  
  # 计算 B 矩阵 (组间离差平方和)
  p <- length(vars_idx)
  B <- matrix(0, p, p)
  for(k in 1:length(ns)){ 
    # 确保转换为数值向量进行计算
    diff <- as.numeric(grp_means[k,]) - grand_mean
    B <- B + ns[k] * (diff %o% diff)
  }
  
  return(det(B))
}

# 2. 重新运行向前法循环
var_seq <- c("x1", "x2", "x3", "x4")
current_vars <- c()
idx_map <- 1:4
names(idx_map) <- var_seq

print("向前法计算 |B|:")
for(v in var_seq) {
  current_vars <- c(current_vars, v)
  d <- calc_det_B(idx_map[current_vars], X_train, groups)
  cat("包含变量:", paste(current_vars, collapse=","), " -> |B| =", d, "\n")
}

# (16) 逐步法 (Stepwise) 
# R 的 MASS 包 stepclass 使用 Wilks lambda。
# 这里为了符合题目“最大化 |B|” 的手动计算逻辑：
# 这是一个简化的演示，实际逐步法需要通过 F 检验决定进出。
# 我们可以使用 MASS::stepDA 或 klaR::stepclass 来做标准的逐步判别。
library(klaR)
# 使用 Wilks' Lambda 进行逐步选择（这是统计软件标准做法）
step_res <- stepclass(groups ~ ., data = data.frame(X_train, groups=groups), method = "lda", direction = "both")
print(step_res)
