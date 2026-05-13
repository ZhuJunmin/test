import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. 加载经典Iris数据集
iris = load_iris()
X, y = iris.data, iris.target
target_names = iris.target_names

# 2. 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 训练AI模型（随机森林）
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. 测试准确率
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 模型在测试集上的准确率: {accuracy:.2%}\n")

# 5. 交互式预测（核心功能）
print("=== Iris鸢尾花AI分类器 ===")
print("请输入4个特征值（用空格隔开）：")
print("花萼长度(sepal length) 花萼宽度(sepal width) 花瓣长度(petal length) 花瓣宽度(petal width)")
print("示例: 5.1 3.5 1.4 0.2")
print(se)

while True:
    try:
        user_input = input("\n输入4个数字（空格隔开），或输入 'q' 退出: ").strip()
        if user_input.lower() == 'q':
            print("👋 第一个AI项目完成！继续加油！")
            break
        features = list(map(float, user_input.split()))
        if len(features) != 4:
            print("❌ 请正好输入4个数字")
            continue
            
        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0][prediction]
        
        print(f"🌸 AI判断结果: {target_names[prediction]}")
        print(f"   置信度: {probability:.1%}")
    except:
        print("❌ 输入格式错误，请重新输入4个数字")