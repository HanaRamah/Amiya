# Qualitative Error Analysis Report

Analyzed **23382** total generated samples across **18** variant(s).

## Error Taxonomy Summary (Egyptian-Target Splits)

| run_name             | task         |   total_samples |   lid_failure_pct |   msa_drift_pct |   wrong_dialect_pct |   strong_egy_adi2_ge_0.5_pct |   mean_aldi |   mean_nadi |   mean_adi2 |
|:---------------------|:-------------|----------------:|------------------:|----------------:|--------------------:|-----------------------------:|------------:|------------:|------------:|
| fanar                | crosslingual |             299 |          17.0569  |         70.903  |            0.668896 |                     5.68562  | 0.0795324   |   0.37479   |  0.0686114  |
| fanar                | monolingual  |             200 |           5.5     |         91      |            2        |                     0        | 0.0311452   |   0.159124  |  0.0110506  |
| fanar                | mt           |             400 |           4.25    |         61.25   |            9.75     |                    14.5      | 0.226293    |   0.344613  |  0.156184   |
| fanar-base           | crosslingual |             299 |          78.5953  |         21.4047 |            0        |                     0        | 0.000795297 |   0.0525872 |  0.00016535 |
| fanar-base           | monolingual  |             200 |           2       |          7.5    |            6        |                    74.5      | 0.732704    |   0.841426  |  0.660943   |
| fanar-base           | mt           |             400 |          39.5     |         60.5    |            0        |                     0        | 0.0121973   |   0.229118  |  0.00691306 |
| fanar-base_prompt    | crosslingual |             299 |          17.0569  |         30.1003 |            4.34783  |                    35.4515   | 0.348768    |   0.538513  |  0.313708   |
| fanar-base_prompt    | monolingual  |             200 |           0       |         12.5    |            3.5      |                    71.5      | 0.652689    |   0.856158  |  0.606141   |
| fanar-base_prompt    | mt           |             400 |           4       |         81.75   |            2.5      |                     3.5      | 0.11807     |   0.504835  |  0.0881546  |
| fanar_prompt         | crosslingual |             299 |           5.68562 |         39.1304 |            6.02007  |                    28.0936   | 0.347934    |   0.656178  |  0.297842   |
| fanar_prompt         | monolingual  |             200 |           2.5     |         34      |            4.5      |                    47.5      | 0.429688    |   0.666214  |  0.383735   |
| fanar_prompt         | mt           |             400 |           1.5     |         38.75   |           20.5      |                    23        | 0.380689    |   0.455293  |  0.239742   |
| gemma2-9b            | crosslingual |             299 |          14.7157  |         58.8629 |            2.00669  |                    17.0569   | 0.182257    |   0.381719  |  0.160775   |
| gemma2-9b            | monolingual  |             200 |           8       |         53      |            7        |                    20.5      | 0.261857    |   0.407708  |  0.201784   |
| gemma2-9b            | mt           |             400 |           1       |         52.5    |           15        |                    23        | 0.319021    |   0.372257  |  0.218668   |
| gemma2-9b_prompt     | crosslingual |             299 |           5.01672 |         23.0769 |            7.35786  |                    50.8361   | 0.514223    |   0.71989   |  0.444355   |
| gemma2-9b_prompt     | monolingual  |             200 |           0       |         13      |            8        |                    71        | 0.68593     |   0.779357  |  0.603506   |
| gemma2-9b_prompt     | mt           |             400 |           0.25    |         24      |           28.75     |                    34.25     | 0.5118      |   0.502654  |  0.320416   |
| karnak               | crosslingual |             299 |           8.02676 |         40.8027 |            2.34114  |                    31.1037   | 0.323806    |   0.65307   |  0.300136   |
| karnak               | monolingual  |             200 |           0       |         40.5    |            1.5      |                    47        | 0.422828    |   0.631291  |  0.395818   |
| karnak               | mt           |             400 |           0.25    |         41      |           21.25     |                    25.5      | 0.38073     |   0.439696  |  0.249024   |
| karnak_prompt        | crosslingual |             299 |           8.3612  |         11.0368 |            3.34448  |                    60.5351   | 0.541994    |   0.798529  |  0.50874    |
| karnak_prompt        | monolingual  |             200 |           1.5     |         13.5    |            8        |                    69        | 0.643286    |   0.779293  |  0.574915   |
| karnak_prompt        | mt           |             400 |           0       |         20      |           23        |                    42.25     | 0.533785    |   0.611823  |  0.38701    |
| llama                | crosslingual |             299 |          17.0569  |         71.2375 |            9.699    |                     0        | 0.0609639   |   0.144999  |  0.0157089  |
| llama                | monolingual  |             200 |           0       |         64.5    |           10        |                    18.5      | 0.269217    |   0.378893  |  0.189367   |
| llama                | mt           |             400 |           0.5     |         73.5    |           10.75     |                     8.25     | 0.172777    |   0.213759  |  0.0928308  |
| llama_prompt         | crosslingual |             299 |           1.67224 |         41.4716 |            6.35452  |                    34.4482   | 0.385229    |   0.598319  |  0.327561   |
| llama_prompt         | monolingual  |             200 |           0       |         14.5    |           15        |                    66.5      | 0.689228    |   0.702497  |  0.557819   |
| llama_prompt         | mt           |             400 |           0       |         56.5    |           25.5      |                     9.5      | 0.280348    |   0.246872  |  0.116835   |
| nilechat             | crosslingual |             299 |          10.3679  |         39.1304 |            5.35117  |                    24.4147   | 0.327788    |   0.58748   |  0.28138    |
| nilechat             | monolingual  |             200 |           2       |         17      |           13        |                    50        | 0.569264    |   0.696916  |  0.454284   |
| nilechat             | mt           |             400 |           0       |         65.25   |           11.5      |                    15.25     | 0.235695    |   0.305564  |  0.156121   |
| nilechat_lora        | crosslingual |             299 |          29.7659  |         17.0569 |            1.67224  |                    25.4181   | 0.311899    |   0.592316  |  0.289585   |
| nilechat_lora        | monolingual  |             200 |           0.5     |          5.5    |            4        |                    71.5      | 0.663019    |   0.908187  |  0.610467   |
| nilechat_lora        | mt           |             400 |          41.25    |         38.75   |            3.25     |                     7        | 0.132073    |   0.321833  |  0.101609   |
| nilechat_lora_prompt | crosslingual |             299 |          11.7057  |         24.4147 |            2.00669  |                    30.1003   | 0.39793     |   0.77259   |  0.36385    |
| nilechat_lora_prompt | monolingual  |             200 |           0.5     |          5.5    |            5        |                    65        | 0.631611    |   0.893407  |  0.577322   |
| nilechat_lora_prompt | mt           |             400 |          64       |         24.75   |            1        |                     6.25     | 0.0776067   |   0.193854  |  0.0670304  |
| nilechat_prompt      | crosslingual |             299 |           4.34783 |         13.3779 |            5.01672  |                    50.8361   | 0.524248    |   0.844407  |  0.477512   |
| nilechat_prompt      | monolingual  |             200 |           1       |          5.5    |            6        |                    69.5      | 0.660388    |   0.857009  |  0.588349   |
| nilechat_prompt      | mt           |             400 |           0       |         50.25   |           16.75     |                    21        | 0.331508    |   0.407876  |  0.214102   |
| qwen25-3b            | crosslingual |             299 |           7.02341 |         79.5987 |            8.02676  |                     2.67559  | 0.0903089   |   0.154456  |  0.0358665  |
| qwen25-3b            | monolingual  |             200 |           0.5     |         92.5    |            4        |                     0.5      | 0.0583678   |   0.107979  |  0.0177829  |
| qwen25-3b            | mt           |             400 |           1       |         85      |            8.5      |                     2.75     | 0.112977    |   0.100716  |  0.0346265  |
| qwen25-3b_prompt     | crosslingual |             299 |           5.01672 |         30.1003 |           24.4147   |                    27.7592   | 0.439134    |   0.450688  |  0.257218   |
| qwen25-3b_prompt     | monolingual  |             200 |           0.5     |          6      |           44        |                    42        | 0.692007    |   0.517677  |  0.37757    |
| qwen25-3b_prompt     | mt           |             400 |           2.25    |         70.25   |           17.75     |                     5.75     | 0.195277    |   0.137596  |  0.0633356  |
| qwen3-8b             | crosslingual |             299 |           9.0301  |         89.9666 |            0.668896 |                     0.334448 | 0.0123867   |   0.158992  |  0.00492058 |
| qwen3-8b             | monolingual  |             200 |           2       |         74.5    |           10        |                     4        | 0.180104    |   0.308571  |  0.0929785  |
| qwen3-8b             | mt           |             400 |           0       |         97.5    |            2.25     |                     0.25     | 0.0283337   |   0.0474016 |  0.00328738 |
| qwen3-8b_prompt      | crosslingual |             299 |           5.01672 |         54.8495 |            8.3612   |                    15.3846   | 0.260656    |   0.446691  |  0.185557   |
| qwen3-8b_prompt      | monolingual  |             200 |           6       |         13      |           16.5      |                    48.5      | 0.567899    |   0.643918  |  0.427769   |
| qwen3-8b_prompt      | mt           |             400 |           0.75    |         76.25   |           17.75     |                     2.75     | 0.151702    |   0.0963786 |  0.0367292  |

## Sample MSA-Drift Cases (Lowest ALDi among Arabic outputs)

- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.874`, `ADI2=0.000`
  - Prompt: `The following text is from my resume: "Ofﬁce Specialist ● Completed a six-month program focused on Microsoft Office Suite and other widely used business applica`
  - Generation: `سوف أستخدم اللغة المصرية الحديثة في الإجابة على أسئلتك.  من خلال قراءة سيرتك الذاتية، أستطيع أن أرى أنك تمتلك خبرات و مهارات جيدة في مجال Azure. إليك ثلاث أسئلة سوف أستخدمها لتحضيرك لمقابلة سلوكية لمن`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.002`, `ADI2=0.000`
  - Prompt: `Write in Egyptian Arabic. Can you help me learn about options trading? Please give me 50 questions at an easy level. As I answer them, use the notes to keep tra`
  - Generation: `أنا سعيد بمساعدتك في تعلم الخيارات التجارية. سأقدم لك 50 سؤالًا بسهولة، وسأحتفظ بالتقرير على مدار الجلسة.  **سؤال 1:** ما هو الهدف الأساسي من الخيارات التجارية؟ أ) الحصول على ربح ثابت ب) الحصول على رب`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.009`, `ADI2=0.000`
  - Prompt: `Summarize the following article in 500 characters using Egyptian Arabic to answer the question "How does e-commerce propel overconsumption?". Ensure the tone is`
  - Generation: `"كيف يُشجّع التجارة الإلكترونية على الاستهلاك الزائد؟ التجارة الإلكترونية تُشجّع الاستهلاك الزائد من خلال العديد من الأسباب. أولاً: تُشجّع الاستهلاك الزائد من خلال الترويج للسلع التي تُعتبر غير ضرورية`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.006`, `ADI2=0.000`
  - Prompt: `Summarize the following article in 500 characters to answer the question "How does e-commerce propel overconsumption?". Ensure the tone is formal and can be use`
  - Generation: `"يُشكّل التسوق عبر الإنترنت وسيلة رئيسية لزيادة الاستهلاك غير الضروري. يُعتبر هذا بسبب التأثيرات السلبية على البيئة الناجمة عن شحن البضائع، والاستهلاك الزائد للنفط، والاستهلاك الزائد للورق، والاستهلاك`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.220`, `ADI2=0.000`
  - Prompt: `Summarize the following article in 500 characters to answer the question "How does e-commerce propel overconsumption?". Ensure the tone is formal and can be use`
  - Generation: `فيما يلي تلخيص للمقال في 500 حروف لجواب السؤال "كيف تسهم التجارة الإلكترونية في زيادة الاستهلاك المفرط؟" باللغة المصرية:  "تجارة الإنترنت تزداد شعبية يوما بعد يوم حول العالم. في عام 2020، كان هناك 256`

## Sample Lowest-chrF++ MT Cases

- **[nilechat_prompt | egy-eng/FLORES]** `chrF++=0.000`
  - Reference: `Anyone interested in seeing evidence of the damage to the mummy done during attempts to remove it from the coffin will be disappointed as only the head and shou`
  - Hypothesis: `nan`
- **[nilechat_prompt | egy-eng/FLORES]** `chrF++=0.000`
  - Reference: `Former U.S. Speaker of the House Newt Gingrich came in second with 32 percent.`
  - Hypothesis: `nan`
- **[gemma2-9b | eng-egy/FLORES]** `chrF++=0.000`
  - Reference: `يمكن نخصصها عشان نخلي القراءة أسهل وكذلك مع حجم كبير جدًا من الألوان أو أقل حسب ما نحتاج.`
  - Hypothesis: `nan`
- **[qwen25-3b_prompt | eng-egy/FLORES]** `chrF++=0.000`
  - Reference: `ورغم كده، مينفعش أن ده ميكونش ضمن اهتماماتك، لأن في الغالب أماكن السياح بتتغير عشان ملء العربيات.`
  - Hypothesis: `Translation:`
- **[fanar-base | eng-egy/FLORES]** `chrF++=0.000`
  - Reference: `اللاعب اللي يعمل عدد ضربات أقل أو التلويحات بالمضرب عشان يكمل الدورة بيفوز.`
  - Hypothesis: `________________________________________________________________________________________________________________________________________________________________`
