模型训练，结果保存，可视化都在main_pipeline.ipynb中进行。

可配置的变量在Model training and optimisation模块下的第二个单元（cell）。

其中：

test_size: numeric, [0,  1.0]。代表百分比，测试数据集在整个数据集中的占比、

model_names: list, 存储需要训练和优化的模型。选项有："desicision_tree", "random_forest", "xgboost", "logistic"。

STRATIFY: boolean, True 或者 False, 表示是否对数据分割进行分层。

DO_SAMPLING: boolean， True 或者 False，表示是否启用采样。

DO_K_FOLD: boolean, True 或者 False， 表示是否使用交叉验证。

K：numeric，integer，表示折叠的数量。

ALLOW_HP_TUNING: boolean, True 或者False，表示是否启用超参数优化。

SEARCH_STRATEGY: str, 表示使用的搜索方法，选项："grid"，"random"，"bayes"。

SCORING: str，表示超参数优化的评分标准，选项："accuracy"，"precision"，"recall"，"f1"，"roc_auc"。

N_ITER: numeric, integer, 表示超参数调优程序的重复次数。


完成训练后，模型会被保存在model_checkpoints当中。
若使用超参数调优，优化后的参数会被保存在tunned_hp.csv当中。

可以在Recreate and explain的模块中进使用该被保存的参数对模型进行复现，以避免长时间的训练时间。

在同一模块，运行响应的单元可以保存模型性能的可视化，包括roc curve, confusion matrix, shap analysis。图片会被保存在results文件夹当中。