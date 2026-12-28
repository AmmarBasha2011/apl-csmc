"""مولّد تلقائياً — مكتبة csmc لـ APL.

مكتبة csmc للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية csmc، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

CSMC_FUNCS = {
    "مكتبة_ادابتيف_مك_اسمك_ادابتيف_مك": "csmc.adaptive_mc.asmc.adaptive_mc",
    "مكتبة_ادابتيف_مك_اسمك_ورث_بروج_بيرب": "csmc.adaptive_mc.asmc.orth_proj_perp",
    "مكتبة_ادابتيف_مك_مك_2_مك_2": "csmc.adaptive_mc.mc2.mc2",
    "مكتبة_ترانسفورم_دلس": "csmc.transform.dls",
    "مكتبة_ترانسفورم_سجراد_تورتش": "csmc.transform.sgrad_torch",
    "مكتبة_ترانسفورم_لس_كونفيكس": "csmc.transform.ls_convex",
    "مكتبة_كس_ونيفورم": "csmc.css.uniform",
    "مكتبة_كسمك_CSMC": "csmc.csmc.CSMC",
    "مكتبة_كسمك_CSMC_N": "csmc.csmc.CSMC_N",
    "مكتبة_كسمك_CSMC_T": "csmc.csmc.CSMC_T",
    "مكتبة_كسمك_CSMC_أساس": "csmc.csmc.CSMCBase",
    "مكتبة_كسمك_CSMC_أساس_ترانسفورم": "csmc.csmc.CSMCBase.transform",
    "مكتبة_كسمك_CSMC_أساس_فيت_ترانسفورم": "csmc.csmc.CSMCBase.fit_transform",
    "مكتبة_كسمك_CSMC_أساس_فيل_كولومنس": "csmc.csmc.CSMCBase.fill_columns",
    "مكتبة_كسمك_فيل_ميثود": "csmc.csmc.FillMethod",
    "مكتبة_مك_سوتا_سجد_SGD": "csmc.mc_sota.sgd.SGD",
    "مكتبة_مك_سوتا_سجد_SGD_N": "csmc.mc_sota.sgd.SGD_N",
    "مكتبة_مك_سوتا_سجد_SGD_T": "csmc.mc_sota.sgd.SGD_T",
    "مكتبة_مك_سوتا_سجد_SGD_أساس": "csmc.mc_sota.sgd.SGDBase",
    "مكتبة_مك_سوتا_سجد_SGD_أساس_سبيكترال_ينيتياليزاتيون": "csmc.mc_sota.sgd.SGDBase.spectral_initialization",
    "مكتبة_مك_سوتا_سجد_SGD_أساس_فيت_ترانسفورم": "csmc.mc_sota.sgd.SGDBase.fit_transform",
    "مكتبة_مك_سوتا_سفب_SVP": "csmc.mc_sota.svp.SVP",
    "مكتبة_مك_سوتا_سفب_SVP_N": "csmc.mc_sota.svp.SVP_N",
    "مكتبة_مك_سوتا_سفب_SVP_T": "csmc.mc_sota.svp.SVP_T",
    "مكتبة_مك_سوتا_سفب_SVP_أساس": "csmc.mc_sota.svp.SVPBase",
    "مكتبة_مك_سوتا_سفب_SVP_أساس_فيت_ترانسفورم": "csmc.mc_sota.svp.SVPBase.fit_transform",
    "مكتبة_مك_سوتا_كوربلوس_CUR": "csmc.mc_sota.curplus.CUR",
    "مكتبة_مك_سوتا_كوربلوس_CUR_N": "csmc.mc_sota.curplus.CUR_N",
    "مكتبة_مك_سوتا_كوربلوس_CUR_T": "csmc.mc_sota.curplus.CUR_T",
    "مكتبة_مك_سوتا_كوربلوس_CUR_أساس": "csmc.mc_sota.curplus.CURBase",
    "مكتبة_مك_سوتا_كوربلوس_CUR_أساس_ترانسفورم": "csmc.mc_sota.curplus.CURBase.transform",
    "مكتبة_مك_سوتا_كوربلوس_CUR_أساس_فيت_ترانسفورم": "csmc.mc_sota.curplus.CURBase.fit_transform",
    "مكتبة_مك_سوتا_كوربلوس_CUR_أساس_فيل_كولومنس": "csmc.mc_sota.curplus.CURBase.fill_columns",
    "مكتبة_مك_سوتا_كوربلوس_فيل_ميثود": "csmc.mc_sota.curplus.FillMethod",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت": "csmc.mc.soft_impute.SoftImpute",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت_N": "csmc.mc.soft_impute.SoftImpute_N",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت_T": "csmc.mc.soft_impute.SoftImpute_T",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت_أساس": "csmc.mc.soft_impute.SoftImputeBase",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت_أساس_سولف": "csmc.mc.soft_impute.SoftImputeBase.solve",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت_أساس_شرينكاج_وبيراتور": "csmc.mc.soft_impute.SoftImputeBase.shrinkage_operator",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت_أساس_فيت": "csmc.mc.soft_impute.SoftImputeBase.fit",
    "مكتبة_مك_سوفت_يمبوت_سوفت_يمبوت_أساس_فيت_ترانسفورم": "csmc.mc.soft_impute.SoftImputeBase.fit_transform",
    "مكتبة_مك_كجم_CGM": "csmc.mc.cgm.CGM",
    "مكتبة_مك_كجم_CGM_N": "csmc.mc.cgm.CGM_N",
    "مكتبة_مك_كجم_CGM_T": "csmc.mc.cgm.CGM_T",
    "مكتبة_مك_كجم_CGM_أساس": "csmc.mc.cgm.CGMBase",
    "مكتبة_مك_كجم_CGM_أساس_سولف": "csmc.mc.cgm.CGMBase.solve",
    "مكتبة_مك_كجم_CGM_أساس_فيت": "csmc.mc.cgm.CGMBase.fit",
    "مكتبة_مك_كجم_CGM_أساس_فيت_ترانسفورم": "csmc.mc.cgm.CGMBase.fit_transform",
    "مكتبة_مك_ن_كومبليتيون_نوكلير_نورم_أدنى": "csmc.mc.nn_completion.NuclearNormMin",
    "مكتبة_مك_ن_كومبليتيون_نوكلير_نورم_أدنى_فيت_ترانسفورم": "csmc.mc.nn_completion.NuclearNormMin.fit_transform",
    "مكتبة_مك_ن_كومبليتيون_نوكلير_نورم_أدنى_ن_كومبليت": "csmc.mc.nn_completion.NuclearNormMin.nn_complete",
    "مكتبة_يرورس_يرورس_ابروكس_ير": "csmc.errors.errors.approx_err",
    "مكتبة_يرورس_يرورس_ابروكس_ير_ونكنون": "csmc.errors.errors.approx_err_unknown",
    "مكتبة_يرورس_يرورس_ابروكس_ير_ونكنون_تورتش": "csmc.errors.errors.approx_err_unknown_torch",
    "مكتبة_يرورس_يرورس_سنر": "csmc.errors.errors.snr",
    "مكتبة_يرورس_يرورس_نماي_ونكنون": "csmc.errors.errors.nmae_unknown",
    "مكتبة_يرورس_يرورس_هيتس": "csmc.errors.errors.hits",
}

CSMC_CONSTS = {
    "مكتبة_سيتينجس_NUM_ثريدس": "csmc.settings.NUM_THREADS",
    "مكتبة_سيتينجس_ونسوبورتيد_MSG": "csmc.settings.UNSUPPORTED_MSG",
    "مكتبة_كسمك_فيل_ميثود_MEAN": "csmc.csmc.FillMethod.MEAN",
    "مكتبة_كسمك_فيل_ميثود_MIN": "csmc.csmc.FillMethod.MIN",
    "مكتبة_كسمك_فيل_ميثود_ZERO": "csmc.csmc.FillMethod.ZERO",
    "مكتبة_كسمك_فيل_ميثود_وسيط": "csmc.csmc.FillMethod.MEDIAN",
    "مكتبة_كسمك_ونسوبورتيد_MSG": "csmc.csmc.UNSUPPORTED_MSG",
    "مكتبة_مك_سوتا_سجد_ونسوبورتيد_MSG": "csmc.mc_sota.sgd.UNSUPPORTED_MSG",
    "مكتبة_مك_سوتا_سفب_ونسوبورتيد_MSG": "csmc.mc_sota.svp.UNSUPPORTED_MSG",
    "مكتبة_مك_سوتا_كوربلوس_فيل_ميثود_MEAN": "csmc.mc_sota.curplus.FillMethod.MEAN",
    "مكتبة_مك_سوتا_كوربلوس_فيل_ميثود_MIN": "csmc.mc_sota.curplus.FillMethod.MIN",
    "مكتبة_مك_سوتا_كوربلوس_فيل_ميثود_ZERO": "csmc.mc_sota.curplus.FillMethod.ZERO",
    "مكتبة_مك_سوتا_كوربلوس_فيل_ميثود_وسيط": "csmc.mc_sota.curplus.FillMethod.MEDIAN",
    "مكتبة_مك_سوتا_كوربلوس_ونسوبورتيد_MSG": "csmc.mc_sota.curplus.UNSUPPORTED_MSG",
    "مكتبة_مك_سوفت_يمبوت_ونسوبورتيد_MSG": "csmc.mc.soft_impute.UNSUPPORTED_MSG",
    "مكتبة_مك_كجم_ونسوبورتيد_MSG": "csmc.mc.cgm.UNSUPPORTED_MSG",
}

IMPORT_MODULES = ['csmc', 'csmc.adaptive_mc.asmc', 'csmc.adaptive_mc.mc2', 'csmc.csmc', 'csmc.css', 'csmc.errors.errors', 'csmc.mc.cgm', 'csmc.mc.nn_completion', 'csmc.mc.soft_impute', 'csmc.mc_sota.curplus', 'csmc.mc_sota.sgd', 'csmc.mc_sota.svp', 'csmc.settings', 'csmc.transform']
IMPORT_CHECK = r"(?<![\w.])(?:csmc)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

CSMC_HELP = [
    "# csmc - مكتبة csmc للغة APL",
]

_CSMC_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _csmc_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in CSMC_CONSTS:
        return CSMC_CONSTS[word]
    if word in CSMC_FUNCS:
        return CSMC_FUNCS[word] + (open_paren or "")
    return match.group(0)


def CSMC_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _CSMC_TOKEN.sub(_csmc_replace, text)
