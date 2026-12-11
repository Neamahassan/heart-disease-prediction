# دليل فهم المشروع وأسئلة الإنترفيو

## 1) المشروع في جملتين (قوليها في الإنترفيو)
"عملت مشروع بيتوقع وجود مرض القلب من 13 قياس طبي. قارنت 4 موديلات بـ Cross-Validation وعملت Hyperparameter Tuning،
وقيمت بـ F1 وRecall وROC-AUC مش Accuracy بس، وفسرت الموديل بـ SHAP، وعملت واجهة Streamlit."

## 2) الداتا
- Heart Disease UCI: حوالي 300 مريض، 13 Feature، التارجت `num` (0 سليم، 1-4 درجات مرض) حولته لـ Binary.
- فيها Missing Values في `ca` و`thal` → عالجتها بـ Imputation جوه الـ Pipeline.

## 3) ليه كل خطوة؟ (الأهم)

**ليه قسمت Train/Test الأول؟** عشان أمنع **Data Leakage**: لو عملت Scaling/Imputation على الداتا كلها قبل التقسيم،
الـ Test بيأثر على الـ mean والـ median اللي الموديل اتدرب بيهم، فالنتيجة بتبقى متفائلة وغير حقيقية.

**ليه Pipeline؟** بيضمن إن الـ Imputation والـ Scaling بيتعملوا `fit` على الـ Train بس، وجوه كل Fold في الـ CV لوحده. ولما أحفظ الموديل، الـ Preprocessing بيتحفظ معاه فالتطبيق بيستقبل بيانات خام.

**ليه Median للـ Imputation؟** مش حساس للـ Outliers (زي chol العالي). والـ Mode للـ Categorical.

**ليه StandardScaler؟** Logistic Regression وSVM حساسين لمقياس الأعمدة. الـ Tree-based (RF, XGBoost) مش محتاجينه، بس مبيضرش، وبيخلي Pipeline واحد لكل الموديلات.

**ليه One-Hot للـ cp وthal؟** دول Categories مش أرقام ليها ترتيب (نوع ألم الصدر 1-4 مش معناه إن 4 أكبر من 2). الـ One-Hot بيمنع الموديل يفهمهم كترتيب. (`ca` عددها 0-3 فعلاً فاتعاملت كرقم.)

**ليه Stratified K-Fold؟** بيحافظ على نسبة المرضى/الأصحاء في كل Fold، مهم لأن الداتا صغيرة. ولما الداتا صغيرة، تقسيمة واحدة Train/Val ممكن تبقى حظ، فالـ CV بيدي تقدير أثبت.

**ليه GridSearchCV على الـ Train بس؟** لو ضبطت الـ Hyperparameters على الـ Test، الـ Test يبقى استُخدم في القرار ومبيبقاش تقييم نزيه. الـ Test بيتفتح مرة واحدة في الآخر.

**ليه اخترت الأحسن بالـ CV مش بالـ Test؟** نفس السبب: الاختيار بالـ Test = Leakage خفيف.

**ليه F1 وRecall مش Accuracy؟** في المجال الطبي، إني أقول لمريض "سليم" (False Negative) أخطر من إني أقول لسليم "مريض" (False Positive). فبراقب الـ Recall. والـ F1 بيوازن بين Precision وRecall. الـ ROC-AUC بيقيس قدرة الموديل على الترتيب بغض النظر عن الـ Threshold.

**يعني إيه ROC-AUC = 0.9؟** لو اخترت مريض ومش مريض عشوائي، الموديل هيدي المريض احتمال أعلى بنسبة 90%.

**الفرق بين Permutation Importance وSHAP؟**
- Permutation: بخلط عمود واحد وأشوف الأداء نزل قد إيه → أهمية الـ Feature **عموماً**.
- SHAP: بيوضح تأثير كل Feature على **كل مريض** ودرجة وجهة التأثير (بيزود الخطر ولا بيقلله).

**ليه XGBoost/RF مش دايماً أحسن؟** الداتا صغيرة وجدولية؛ الموديلات البسيطة (Logistic Regression) غالباً بتنافس. لو النتيجة قريبة، الأبسط والأسهل في التفسير أفضل. (قولي اللي طلع معاكي فعلاً.)

## 4) أسئلة متوقعة وإجابات مختصرة
| السؤال | الإجابة |
|---|---|
| إيه الـ Overfitting وإزاي اتعاملتي معاه؟ | الموديل بيحفظ الـ Train. اتعاملت بالـ CV، وتحديد max_depth وregularization (C)، وتقييم على Test منفصل. |
| الداتا صغيرة، تثقي في النتيجة؟ | لأ بشكل كامل؛ فيه تباين عالي وملوش External Validation، وده مذكور في الـ Limitations. |
| لو الداتا Imbalanced؟ | Stratified split، مقاييس F1/Recall/PR-AUC، `class_weight`، أو SMOTE (جوه الـ CV بس). |
| إزاي تحسنيه؟ | داتا أكبر، Feature Engineering، Calibration، External validation، Threshold tuning لرفع الـ Recall. |
| ليه التطبيق مش تشخيص؟ | تعليمي، الداتا صغيرة ومن مصدر واحد، ومفيش اعتماد طبي. |
| إيه الـ Threshold؟ | الحد اللي فوقه نقول "مريض" (0.5 افتراضي). نقدر نخفضه عشان نزود الـ Recall على حساب الـ Precision. |

## 5) قبل الإنترفيو تأكدي إنك تقدري تشرحي:
- [ ] كل سطر في `src/train.py`
- [ ] ليه الترتيب: Split → Pipeline → CV → Test
- [ ] معنى كل رقم في جدول النتائج
- [ ] أهم 3 Features في الـ SHAP وليه منطقية طبياً (cp, thalach, oldpeak, ca, thal)
- [ ] إيه اللي كنتي هتغيريه لو معاكي وقت أكتر
