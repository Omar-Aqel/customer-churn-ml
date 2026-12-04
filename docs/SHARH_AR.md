<div dir="rtl">

# شرح المشروع بالعربي: توقّع مغادرة العملاء (Customer Churn Prediction)

هذا الملف لك أنت، لتفهم كل جزء في المشروع وتقدر تشرحه بثقة في أي مقابلة عمل.
ملف `README.md` الإنجليزي هو للزوار ومسؤولي التوظيف على GitHub.

---

## 1. فكرة المشروع باختصار

شركة اتصالات عندها آلاف العملاء، وكل شهر يلغي جزء منهم اشتراكه ويذهب لشركة منافسة. هذا اسمه **Churn** (مغادرة العملاء).

المشروع يبني نموذج **Machine Learning** يتعلّم من بيانات 7,043 عميل سابق، ثم يتوقع لأي عميل جديد:

1. **ما احتمال أن يغادر؟** (رقم بين 0% و100%)
2. **لماذا؟** أهم 5 أسباب رفعت أو خفّضت احتماله (باستخدام SHAP)
3. **ماذا نفعل؟** توصيات عملية لفريق الاحتفاظ بالعملاء (مثلاً: اعرض عليه خصم لعقد سنوي)

### لماذا هذا المشروع مهم للشركات؟
- الحصول على عميل جديد يكلّف الشركة أكثر بكثير من الحفاظ على عميل موجود.
- إذا عرفت الشركة **مسبقاً** من سيغادر، تقدر تتواصل معه وتعطيه عرضاً قبل أن يرحل.
- نفس الفكرة تُستخدم في البنوك، شركات الاشتراكات (Netflix, Spotify)، شركات SaaS، شركات التأمين... لذلك المشروع يناسب وظائف كثيرة.

### ماذا يُثبت المشروع عنك لمسؤول التوظيف؟
إنك لا تعرف فقط "تدريب نموذج" في Notebook، بل تعرف **دورة حياة المشروع كاملة**:

| المرحلة | أين في المشروع | المهارة |
|---|---|---|
| تحليل البيانات (EDA) | `notebooks/01_eda.ipynb` | pandas, matplotlib, التفكير التحليلي |
| تنظيف البيانات | `src/churn/data.py` | Data cleaning |
| هندسة الميزات | `src/churn/features.py` | Feature engineering, scikit-learn Pipelines |
| تدريب ومقارنة النماذج | `src/churn/train.py` | Cross-validation, XGBoost, class imbalance |
| التقييم | `src/churn/evaluate.py` | ROC-AUC, Precision/Recall, Threshold tuning |
| تفسير النموذج | `src/churn/explain.py` | Explainable AI (SHAP) |
| نشر النموذج كخدمة | `api/main.py` | FastAPI, REST API, Pydantic |
| واجهة للمستخدم | `app/streamlit_app.py` | Streamlit, Data apps |
| الاختبارات | `tests/` | pytest, Unit & API testing |
| الأتمتة | `.github/workflows/ci.yml` | CI/CD, GitHub Actions |
| الحاويات | `Dockerfile`, `docker-compose.yml` | Docker |

---

## 2. البيانات

- **المصدر:** IBM Telco Customer Churn (بيانات عامة ومشهورة، موجودة أيضاً على Kaggle).
- **الحجم:** 7,043 عميل × 21 عمود.
- **العمود الهدف (Target):** `Churn` = هل غادر العميل؟ (Yes/No)
- **نسبة المغادرة:** 26.5% تقريباً، يعني البيانات **غير متوازنة (Imbalanced)**: الذين بقوا أكثر بكثير من الذين غادروا.

### أهم الأعمدة
| العمود | معناه |
|---|---|
| `tenure` | عدد الأشهر التي قضاها العميل مع الشركة |
| `Contract` | نوع العقد: شهري، سنة، سنتين |
| `MonthlyCharges` | الفاتورة الشهرية |
| `TotalCharges` | مجموع ما دفعه منذ البداية |
| `InternetService` | نوع الإنترنت: DSL، ألياف (Fiber optic)، لا يوجد |
| `PaymentMethod` | طريقة الدفع |
| `OnlineSecurity`, `TechSupport`... | خدمات إضافية مشترك فيها أو لا |

### مشكلة وجدناها في البيانات وكيف حلّلناها
عمود `TotalCharges` مخزّن كنص، وفيه 11 خانة فارغة. عند الفحص تبيّن أن هؤلاء العملاء الـ 11 عندهم `tenure = 0`، يعني عملاء جدد لم يدفعوا أي فاتورة بعد. لذلك **لم نحذفهم** بل وضعنا القيمة 0 لأنها القيمة المنطقية الصحيحة.
> هذه نقطة ممتازة لتذكرها في المقابلة: "لم أحذف البيانات الناقصة بشكل أعمى، بل فهمت سببها أولاً."

---

## 3. شرح كل ملف خطوة بخطوة

### `src/churn/config.py`
مكان واحد لكل الإعدادات: المسارات، أسماء الأعمدة، الـ random seed. أي تغيير يتم هنا فقط بدل أن يكون مبعثراً في الكود.

### `src/churn/data.py`
- `download_data()`: يحمّل ملف البيانات من الإنترنت إذا لم يكن موجوداً.
- `normalize_features()`: يوحّد شكل البيانات (يحوّل `TotalCharges` لرقم، ويحوّل `SeniorCitizen` من 0/1 إلى No/Yes). **نفس الدالة تُستخدم في التدريب وفي التوقع**، وهذا يمنع مشكلة شائعة اسمها *training-serving skew* (أن يرى النموذج البيانات بشكل مختلف وقت التشغيل عن وقت التدريب).
- `clean()`: ينظّف البيانات ويحوّل `Churn` إلى 0 و 1.

### `src/churn/features.py` (هندسة الميزات)
أضفنا 3 ميزات جديدة من فهمنا للمشكلة:
1. `avg_monthly_spend`: متوسط ما دفعه فعلياً كل شهر (`TotalCharges / tenure`).
2. `num_services`: عدد الخدمات المشترك فيها. فكرة: كلما زادت خدماته، صعب عليه أن يترك.
3. `tenure_group`: تقسيم مدة الاشتراك لمجموعات (0-12 شهر، 13-24...). لأن التحليل أظهر أن السنة الأولى هي الأخطر.

ثم `ColumnTransformer`:
- الأعمدة الرقمية ← `StandardScaler` (توحيد المقياس).
- الأعمدة النصية ← `OneHotEncoder` (تحويل كل قيمة لعمود 0/1).

وكل هذا داخل **`Pipeline` واحد** مع النموذج. الفائدة: نحفظ ملفاً واحداً فيه كل شيء، وعند التوقع نعطيه بيانات العميل الخام فيقوم بكل الخطوات وحده. وأيضاً يمنع **Data Leakage** أثناء الـ Cross-validation (الـ Scaler يتعلم فقط من بيانات التدريب في كل fold).

### `src/churn/train.py` (التدريب)
1. يقسم البيانات: 80% تدريب، 20% اختبار (`stratify` ليحافظ على نفس نسبة المغادرة في القسمين).
2. يجرب 3 نماذج:
   - **Logistic Regression**: نموذج بسيط وسريع وسهل التفسير (Baseline).
   - **Random Forest**: مجموعة أشجار قرار.
   - **XGBoost**: Gradient Boosting، غالباً الأقوى في البيانات الجدولية.
3. يقيّم كل نموذج بـ **5-fold Stratified Cross-Validation** على بيانات التدريب فقط.
4. يختار الأفضل حسب **ROC-AUC**.
5. يضبط **عتبة القرار (Threshold)** (شرح بالأسفل).
6. يقيّم النموذج المختار **مرة واحدة فقط** على بيانات الاختبار.
7. يحفظ النموذج في `models/churn_model.joblib` والنتائج في `reports/metrics.json` والرسومات في `docs/images/`.

**التعامل مع عدم التوازن:** استخدمنا `class_weight="balanced"` و `scale_pos_weight` في XGBoost، ليعطي النموذج أهمية أكبر للعملاء المغادرين (الأقلية).

### `src/churn/evaluate.py`
حساب المقاييس ورسم المنحنيات: ROC، مصفوفة الالتباس (Confusion Matrix)، Precision/Recall حسب العتبة، وأهمية الميزات.

### `src/churn/explain.py` (تفسير النموذج)
يستخدم **SHAP values**: لكل عميل، كم ساهمت كل ميزة في رفع أو خفض احتمال مغادرته.
- مثال: "العقد الشهري رفع الخطر كثيراً، لكن وجود دعم فني خفّضه قليلاً".
- لأن `OneHotEncoder` يقسم `Contract` لثلاثة أعمدة، الكود **يجمعها مرة ثانية** لتظهر كميزة واحدة مفهومة لصاحب العمل.

### `src/churn/predict.py`
الدالة الوحيدة التي تُستخدم للتوقع، يستدعيها الـ API والواجهة معاً (بدون تكرار كود). وتعطي:
- الاحتمال، والقرار (يغادر/لا)، ومستوى الخطر (منخفض/متوسط/عالي)، وأهم 5 أسباب، وتوصيات.

### `api/main.py` (FastAPI)
| Endpoint | الوظيفة |
|---|---|
| `GET /health` | هل الخدمة شغالة؟ وأي نموذج محمّل؟ |
| `GET /model/metrics` | نتائج تقييم النموذج |
| `POST /predict` | توقع لعميل واحد مع التفسير |
| `POST /predict/batch` | توقع لحتى 5,000 عميل مرة واحدة |

`Pydantic` يتحقق من صحة المدخلات تلقائياً: لو أرسلت `"Contract": "Weekly"` يرجع خطأ 422 واضح. وتوثيق تفاعلي جاهز على `/docs`.

### `app/streamlit_app.py` (الواجهة)
3 صفحات:
1. **Score a customer**: نموذج إدخال لعميل واحد ← احتمال + سبب + توصيات.
2. **Score a file**: رفع ملف CSV لمئات العملاء ← جدول مرتب حسب الخطر + تحميل النتائج.
3. **Model report**: أداء النموذج والرسومات.

لو وضعت متغير البيئة `CHURN_API_URL` الواجهة تتكلم مع الـ API بدل تحميل النموذج بنفسها (هكذا تعمل في Docker). هذا يشبه بنية **Microservices** الحقيقية.

### `tests/`
اختبارات `pytest` تبني نموذجاً صغيراً على بيانات مصطنعة (synthetic)، لذلك تعمل بدون إنترنت وبسرعة. تختبر: التنظيف، الميزات، التوقع، الـ API، والتحقق من المدخلات الخاطئة.

### `.github/workflows/ci.yml`
مع كل `push` على GitHub يشغّل تلقائياً `ruff` (فحص جودة الكود) و `pytest`. تظهر علامة ✓ خضراء بجانب كل commit، وهذا يعطي انطباعاً احترافياً.

---

## 4. النتائج

قارنّا 3 نماذج على 5,634 عميل بالـ Cross-validation، ثم اختبرنا مرة واحدة على 1,409 عميل لم يرهم النموذج أبداً:

| النموذج | ROC-AUC (Cross-validation) | ROC-AUC (Test) |
|---|---|---|
| **Logistic Regression** (المختار) | 0.846 ± 0.011 | 0.842 |
| Random Forest | 0.847 ± 0.009 | 0.842 |
| XGBoost | 0.846 ± 0.010 | 0.844 |

### نقطة مهمة جداً: لماذا اخترنا Logistic Regression مع أن Random Forest أعلى قليلاً؟
الفرق بين النماذج الثلاثة أقل من 0.001، بينما "الضجيج" (الانحراف المعياري بين الـ folds) حوالي 0.01، يعني **أكبر بعشر مرات**. إذن الفرق صدفة وليس حقيقياً، والنماذج الثلاثة **متعادلة**.

في هذه الحالة نطبّق قاعدة معروفة اسمها **One-standard-error rule**: نختار **أبسط** نموذج نتيجته ضمن انحراف معياري واحد من الأفضل. والنتيجة:
- حجم النموذج **3.6 KB** فقط (Random Forest كان 6 MB).
- التدريب كله يأخذ 29 ثانية بدل 4 دقائق.
- التفسير بـ SHAP **دقيق تماماً** وسريع.

> هذه من أقوى النقاط في المشروع للمقابلة: تُظهر أنك لا تطارد رقماً أعلى بشكل أعمى، بل تفهم الإحصاء وتوازن بين الدقة والبساطة.

### لماذا ROC-AUC وليس Accuracy؟
لأن البيانات غير متوازنة: نموذج غبي يقول دائماً "لن يغادر" يحصل على دقة (Accuracy) حوالي 73%! بينما ROC-AUC يقيس قدرة النموذج على **ترتيب** العملاء من الأخطر للأقل خطراً، بغض النظر عن العتبة.

### ما هي عتبة القرار (Threshold) ولماذا غيّرناها؟
النموذج يعطي احتمالاً، ونحن نقرر: إذا الاحتمال ≥ العتبة ← "سيغادر".
- العتبة الافتراضية 0.5.
- لكن في هذه المشكلة، **أن يفوتنا عميل سيغادر (False Negative) أغلى بكثير** من أن نرسل عرضاً لعميل كان سيبقى (False Positive).
- لذلك اخترنا العتبة التي تعظّم **F2 score** (يعطي Recall وزناً ضعف Precision).
- اخترناها على تنبؤات الـ Cross-validation وليس على بيانات الاختبار، حتى لا نغش.

النتيجة على بيانات الاختبار (374 عميل غادروا فعلاً):

| العتبة | Recall (كم مغادر اكتشفنا) | Precision | كم مغادر فاتنا |
|---|---|---|---|
| 0.50 (الافتراضية) | 79% | 50% | 78 من 374 |
| **0.32 (المضبوطة)** | **92%** | 44% | **29 فقط من 374** |

يعني بتغيير رقم واحد، صرنا نكتشف **49 عميلاً إضافياً** قبل أن يغادروا. الثمن: عروض أكثر لعملاء كانوا سيبقون، وهي تكلفة أقل بكثير من خسارة العميل.

### أهم أسباب المغادرة (من SHAP)
1. **مدة الاشتراك (tenure):** العملاء الجدد هم الأخطر. 47.4% من عملاء السنة الأولى غادروا، مقابل 9.5% فقط بعد 4 سنوات.
2. **نوع العقد:** 42.7% من أصحاب العقد الشهري غادروا، مقابل 2.8% فقط من أصحاب عقد السنتين.
3. **نوع الإنترنت:** عملاء الألياف (Fiber optic) يغادرون أكثر رغم أن الخدمة أسرع، غالباً بسبب السعر.
4. **الفاتورة الشهرية.**
5. **خدمة الحماية (Online security) والدعم الفني:** من عنده حماية نسبة مغادرته 14.6% مقابل 41.8% لمن ليس عنده.

---

## 5. كيف تشغّل المشروع على Windows

افتح PowerShell داخل مجلد المشروع:

```powershell
# 1) إنشاء بيئة افتراضية وتفعيلها
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) تثبيت المكتبات والمشروع
pip install -r requirements-dev.txt
pip install -e .

# 3) تحميل البيانات وتدريب النموذج (حوالي دقيقة)
python -m churn.train

# 4) تشغيل الاختبارات
pytest

# 5) تشغيل الـ API ثم افتح http://127.0.0.1:8000/docs
uvicorn api.main:app --reload

# 6) في نافذة ثانية: تشغيل الواجهة ثم افتح http://localhost:8501
streamlit run app/streamlit_app.py
```

> **ملاحظة:** إذا ظهر خطأ عند تفعيل البيئة، شغّل مرة واحدة:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
>
> إذا ظهر خطأ *long path* عند تثبيت المكتبات، ضع المشروع في مسار قصير مثل `C:\dev\customer-churn-ml`.

أو بـ Docker (يشغّل الـ API والواجهة معاً):
```powershell
docker compose up --build
```

---

## 6. كيف ترفعه على GitHub وتجعله يلفت النظر

### أ) إنشاء الـ Repository
1. ادخل GitHub ← **New repository**.
2. الاسم: `customer-churn-ml`
3. الوصف (Description):
   `End-to-end ML project: predicts customer churn with XGBoost/Scikit-learn, explains each prediction with SHAP, served via FastAPI and a Streamlit app. Tested, Dockerized, CI on GitHub Actions.`
4. اجعله **Public**، ولا تضف README أو .gitignore (موجودين عندنا).

### ب) رفع الكود
المشروع فيه `git` جاهز وأول commit موجود. فقط:
```powershell
git remote add origin https://github.com/<اسم-حسابك>/customer-churn-ml.git
git push -u origin main
```

### ج) تحسينات مهمة بعد الرفع
1. **Topics**: من صفحة الـ repo ← ⚙️ بجانب About ← أضف:
   `machine-learning` `python` `scikit-learn` `xgboost` `shap` `fastapi` `streamlit` `churn-prediction` `data-science` `docker`
2. **Pin**: من صفحة بروفايلك ← *Customize your pins* ← اختر هذا المشروع. اجعله **أول** مشروع.
3. **صور الواجهة**: موجودة في `docs/images/app_result.jpg` و `app_batch.jpg` ومربوطة في الـ README. إذا أردت صوراً أوضح، شغّل الواجهة على شاشتك وخذ screenshot بنفس الأسماء.
4. **نشر مجاني أونلاين (اختياري لكن قوي جداً):** على [Streamlit Community Cloud](https://streamlit.io/cloud) اربط الـ repo واختر `app/streamlit_app.py`. ضع الرابط في أعلى الـ README. مسؤول التوظيف يحب أن يجرّب بنقرة واحدة.

### د) إضافته لـ README البروفايل
في ملف README البروفايل (الذي فيه مشاريعك الخمسة) أضف سطراً مثل:

```markdown
### Customer Churn Prediction — Python · ML
Predicts which telecom customers will cancel (ROC-AUC 0.84), explains every prediction with SHAP,
and serves it through a FastAPI service and a Streamlit app. Tested with pytest, Dockerized, CI on GitHub Actions.
[Code](https://github.com/<اسم-حسابك>/customer-churn-ml)
```

---

## 7. أسئلة متوقعة في المقابلة وإجاباتها

**1. اشرح المشروع في دقيقة.**
> بنيت نموذج يتوقع أي عملاء شركة اتصالات سيلغون اشتراكهم. حللت بيانات 7,000 عميل، قارنت 3 نماذج بالـ Cross-validation، اخترت الأفضل وضبطت عتبة القرار لتلتقط أكبر عدد من المغادرين. كل توقع مشروح بـ SHAP مع توصية عملية، والنموذج منشور كـ REST API بـ FastAPI مع واجهة Streamlit، ومختبر بـ pytest ويعمل بـ Docker.

**2. لماذا اخترت هذا النموذج تحديداً؟**
> لم أختر مسبقاً؛ قارنت Logistic Regression و Random Forest و XGBoost بنفس الطريقة (5-fold CV) واخترت صاحب أعلى ROC-AUC. النتيجة أن الثلاثة متعادلين (الفرق 0.001 والانحراف المعياري 0.01)، فطبقت One-standard-error rule واخترت Logistic Regression لأنه الأبسط: أصغر وأسرع وتفسيره دقيق، بدون أي خسارة حقيقية في الأداء.

**3. البيانات غير متوازنة، كيف تعاملت معها؟**
> بـ `class_weight` و `scale_pos_weight` بدل تكرار البيانات (oversampling)، واستخدمت `stratify` في التقسيم وفي الـ CV، وقيّمت بـ ROC-AUC و PR-AUC و Recall بدل Accuracy، وضبطت العتبة.

**4. ما الفرق بين Precision و Recall؟**
> Precision: من الذين قلنا إنهم سيغادرون، كم واحد غادر فعلاً؟ Recall: من كل الذين غادروا فعلاً، كم واحد اكتشفنا؟ هنا الـ Recall أهم لأن خسارة عميل أغلى من عرض خصم.

**5. لماذا لم تستخدم العتبة 0.5؟**
> لأن 0.5 لا تأخذ تكلفة الأخطاء بالحسبان. اخترت العتبة التي تعظّم F2 على تنبؤات الـ CV، فارتفع الـ Recall بشكل واضح.

**6. ما هو Data Leakage وكيف منعته؟**
> هو أن تتسرب معلومات من بيانات الاختبار للتدريب، فتظهر نتائج أفضل من الحقيقة. منعته بوضع كل المعالجة داخل `Pipeline` (الـ Scaler يتعلم من التدريب فقط في كل fold)، وبضبط العتبة على تنبؤات الـ CV وليس على بيانات الاختبار، واستخدام بيانات الاختبار مرة واحدة فقط في النهاية.

**7. ما هو SHAP؟**
> طريقة من نظرية الألعاب (Shapley values) توزّع "الفضل" في التوقع على الميزات. لكل عميل تقول: هذه الميزة رفعت الخطر بكذا، وهذه خفضته بكذا. مهم لأن فريق العمل لا يثق بنموذج "صندوق أسود".

**8. ما هو ROC-AUC؟**
> احتمال أن يعطي النموذج لعميل مغادر عشوائي درجة أعلى من عميل باقٍ عشوائي. 0.5 = تخمين عشوائي، 1.0 = مثالي.

**9. ما هي الـ Cross-validation ولماذا 5 folds؟**
> نقسم بيانات التدريب لـ 5 أجزاء، ندرب على 4 ونختبر على الخامس، ونكرر 5 مرات. نحصل على متوسط وانحراف معياري، فنعرف إذا الفرق بين النماذج حقيقي أم صدفة.

**10. لماذا FastAPI؟**
> سريع، يتحقق من المدخلات تلقائياً بـ Pydantic، ويولّد توثيق تفاعلي (Swagger) تلقائياً. أي نظام آخر في الشركة (CRM مثلاً) يقدر يرسل طلب ويأخذ التوقع.

**11. كيف تختبر نموذج ML؟**
> أختبر الكود وليس الدقة فقط: التنظيف يعالج القيم الفارغة، الميزات لا تقسم على صفر، الاحتمالات بين 0 و1، عميل بعقد سنتين يأخذ خطراً أقل من عميل جديد بعقد شهري، والـ API يرفض المدخلات الخاطئة.

**12. ماذا ستفعل لو النموذج دخل الإنتاج فعلاً؟**
> أراقب **Data drift** (تغير توزيع البيانات)، أعيد التدريب دورياً، أسجل التوقعات وأقارنها بما حدث فعلاً، وأجرب A/B test لقياس هل عروض الاحتفاظ تقلل المغادرة فعلاً.

**13. ما أصعب شيء واجهته؟**
> جمع قيم SHAP للأعمدة بعد One-Hot Encoding لتظهر كميزة واحدة مفهومة (Contract بدل ثلاثة أعمدة)، ومنع اختلاف المعالجة بين التدريب والتشغيل باستخدام نفس الدالة في الحالتين.

**14. كيف ممكن تحسّن النموذج؟**
> ضبط المعاملات (Hyperparameter tuning) بـ Optuna، معايرة الاحتمالات (Calibration)، إضافة بيانات سلوكية (شكاوى، استخدام)، وربط العتبة بتكلفة حقيقية (قيمة العميل مقابل تكلفة العرض).

**15. ما أهم نتيجة عملية خرجت بها؟**
> أن ضبط عتبة القرار كان أهم من اختيار النموذج: النماذج الثلاثة متعادلة، لكن تغيير العتبة من 0.5 إلى 0.32 رفع نسبة اكتشاف المغادرين من 79% إلى 92%. وعملياً: العقد الشهري والسنة الأولى هما أخطر شيء، فأفضل استثمار للشركة هو متابعة العملاء الجدد وتحويلهم لعقود سنوية.

---

## 8. جمل جاهزة للسيرة الذاتية (CV) و LinkedIn

**في قسم Projects بالسيرة الذاتية (اختر 2-3 نقاط):**
- Built an end-to-end churn prediction system in Python on 7,043 telecom customers; compared Logistic Regression, Random Forest and XGBoost with 5-fold cross-validation and shipped the simplest model within one standard error (test ROC-AUC **0.84**).
- Tuned the decision threshold for business cost (F2), raising recall from **79%** to **92%** of leaving customers.
- Explained every prediction with SHAP and turned the top drivers into retention recommendations.
- Served the model through a validated FastAPI REST API and a Streamlit app; covered with pytest, containerized with Docker, CI on GitHub Actions.

**منشور LinkedIn قصير:**
> Just shipped a new project: a customer churn prediction system in Python.
> It compares 3 models, picks the best with cross-validation, explains each prediction with SHAP, and runs as a FastAPI service with a Streamlit front end.
> Biggest lesson: on imbalanced data, the decision threshold matters as much as the model. Tuning it lifted recall from 79% to 92%.
> Code: <رابط الـ repo>
> #MachineLearning #Python #DataScience

</div>
