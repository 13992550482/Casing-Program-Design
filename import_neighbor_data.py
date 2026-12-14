"""邻井原始数据导入：一井一表，按 MD 写入测井、录井和井身结构数据。"""

import math
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP

import numpy as np
import pandas as pd

import create_NeighborWellDB as db_builder
from connection import DB_PATH, get_connection


# ============================================================
# 基本配置
# ============================================================

# 当前导入井号
WELL_ID = "A01"

# Excel 文件路径（均为当前 WELL_ID 指定的同一口井；文件中不需要 well_id 列）
CEJING_FILE = r"D:\ML\CeJing.xlsx"
LUJING_FILE = r"D:\ML\LuJing.xlsx"
STRUCTURE_FILE = r"D:\ML\Neighborwellstructure.xlsx"

# 井号就是数据库中的表名，不再使用统一的 neighbor_well_data 表。

# 数据库 MD 网格间隔：0.01 m
MD_STEP = db_builder.MD_STEP  # 与建库模块使用相同的网格间隔


# ============================================================
# 测井曲线正常范围
# ============================================================

# 边界值有效
# Excel 中单位必须与这里一致
LOG_RANGES = {
    "AC": (40.0, 200.0),   # μs/ft
    "GR": (0.0, 200.0),    # API
    "DEN": (1.5, 3.0),     # g/cm³
}


# ============================================================
# 本输入模块负责写入数据库的字段
# ============================================================

LOGGING_DB_FIELDS = [
    "TVD",
    "INC",
    "AZIM",
    "AC",
    "GR",
    "DEN",
    "Lith",
    "geol_time",
]

CASING_DB_FIELDS = [
    "section_no",
    "bit_size",
    "casing_size",
    "hanger_type",
]


# ============================================================
# Excel 读取
# ============================================================

def read_table(path, label):
    """
    读取 Excel，规范列名和空白值。

    Excel 无需提供 well_id 列。
    当前井号只由文件顶部的 WELL_ID 人为指定。
    """
    df = pd.read_excel(path)

    # 去除列名前后的空格
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # 兼容部分旧表头
    df = df.rename(
        columns={
            "LITH": "Lith",
            "TOP": "top_MD",
            "BOTTOM": "bottom_MD",
        }
    )

    if df.columns.duplicated().any():
        raise ValueError(
            f"{label}存在重复列名"
        )

    # 空字符串、空白字符串统一作为缺失值
    df = df.replace(
        r"^\s*$",
        np.nan,
        regex=True,
    )

    return df.reset_index(drop=True)


# ============================================================
# 基础工具
# ============================================================

def require_columns(df, columns, label):
    """检查必要字段是否存在。"""

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{label}缺少列："
            f"{', '.join(missing)}"
        )


def keep_rows(df, valid, reason):
    """
    根据布尔条件保留有效记录。

    同时输出删除的数据数量。
    """

    valid = np.asarray(
        valid,
        dtype=bool,
    )

    deleted = int(
        (~valid).sum()
    )

    print(
        f"{reason}："
        f"删除 {deleted} 行"
    )

    return (
        df.loc[valid]
        .copy()
        .reset_index(drop=True)
    )


def to_numeric(df, columns):
    """
    将指定字段转换成数值。

    无法转换的值自动变成 NaN。
    """

    df = df.copy()

    for column in columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    return df


# ============================================================
# 获取测井最大 MD
# ============================================================

def get_logging_max_md(df):
    """
    从原始测井数据中获取最大有效 MD。

    这里只判断：
        MD 是数值
        MD 有限
        MD >= 0

    不受 AC / GR / DEN 是否异常影响。

    因此即使井底最后几个测井曲线值异常，
    数据库仍然按照实际测井最大 MD 建立。
    """

    require_columns(
        df,
        ["MD"],
        "测井表",
    )

    md = pd.to_numeric(
        df["MD"],
        errors="coerce",
    )

    values = md.to_numpy(
        dtype=float
    )

    valid = (
        np.isfinite(values)
        & (values >= 0)
    )

    if not valid.any():

        raise ValueError(
            "测井表中没有有效的非负 MD"
        )

    return float(
        values[valid].max()
    )


# ============================================================
# TVD 最小曲率法
# ============================================================

def calculate_tvd_min_curvature(
    MD,
    INC,
    AZIM,
):
    """
    使用最小曲率法计算 TVD。

    深度单位：
        m

    INC / AZIM 单位：
        degree

    首测点以上假定为垂直井段。
    """

    md, inc, azim = [

        np.asarray(
            values,
            dtype=float,
        )

        for values in (
            MD,
            INC,
            AZIM,
        )
    ]

    # 必须是一维数组
    if any(
        values.ndim != 1
        for values in (
            md,
            inc,
            azim,
        )
    ):

        raise ValueError(
            "MD、INC、AZIM 必须为一维数组"
        )

    # 长度检查
    if (
        len(md) == 0
        or not (
            len(md)
            == len(inc)
            == len(azim)
        )
    ):

        raise ValueError(
            "轨迹数据不能为空且长度必须一致"
        )

    # 必须是有限数值
    if not all(
        np.isfinite(values).all()
        for values in (
            md,
            inc,
            azim,
        )
    ):

        raise ValueError(
            "轨迹数据必须是有限数值"
        )

    # MD 必须非负并严格递增
    if (
        (md < 0).any()
        or (np.diff(md) <= 0).any()
    ):

        raise ValueError(
            "MD 必须非负且严格递增"
        )

    # INC 范围
    if (
        (inc < 0)
        | (inc > 180)
    ).any():

        raise ValueError(
            "INC 必须在 0~180 度之间"
        )

    # 转换成弧度
    inc = np.deg2rad(
        inc
    )

    azim = np.deg2rad(
        np.mod(
            azim,
            360.0,
        )
    )

    tvd = np.zeros(
        len(md),
        dtype=float,
    )

    # 首测点以上假定为垂直井段
    tvd[0] = md[0]

    for i in range(
        1,
        len(md),
    ):

        cosine = (
            math.cos(
                inc[i - 1]
            )
            * math.cos(
                inc[i]
            )
            + math.sin(
                inc[i - 1]
            )
            * math.sin(
                inc[i]
            )
            * math.cos(
                azim[i]
                - azim[i - 1]
            )
        )

        dogleg = math.acos(
            float(
                np.clip(
                    cosine,
                    -1.0,
                    1.0,
                )
            )
        )

        if (
            math.pi
            - dogleg
            < 1e-7
        ):

            raise ValueError(
                "相邻测点方向接近完全相反，"
                "无法可靠计算 TVD"
            )

        if dogleg < 1e-10:

            rf = 1.0

        else:

            rf = (
                2.0
                / dogleg
                * math.tan(
                    dogleg / 2.0
                )
            )

        delta_tvd = (
            0.5
            * (
                md[i]
                - md[i - 1]
            )
            * rf
            * (
                math.cos(
                    inc[i - 1]
                )
                + math.cos(
                    inc[i]
                )
            )
        )

        tvd[i] = (
            tvd[i - 1]
            + delta_tvd
        )

    if not np.isfinite(
        tvd
    ).all():

        raise ValueError(
            "计算出的 TVD 存在无效值"
        )

    return tvd


# ============================================================
# 测井数据清洗
# ============================================================

def clean_logging(df):
    """
    清洗测井数据。

    注意：
        不插值
        不补点
        清洗阶段保留原始测井 MD，入库前统一四舍五入
    """

    require_columns(
        df,
        [
            "MD",
            "INC",
            "AZIM",
            "AC",
            "GR",
            "DEN",
        ],
        "测井表",
    )

    numeric_columns = [
        "MD",
        "INC",
        "AZIM",
        "AC",
        "GR",
        "DEN",
    ]

    if "TVD" in df.columns:
        numeric_columns.append(
            "TVD"
        )

    df = to_numeric(
        df,
        numeric_columns,
    )

    # ========================================================
    # 1. 检查 MD / INC / AZIM
    # ========================================================

    trajectory_values = (
        df[
            [
                "MD",
                "INC",
                "AZIM",
            ]
        ]
        .to_numpy(
            dtype=float
        )
    )

    valid = np.isfinite(
        trajectory_values
    ).all(axis=1)

    valid &= (
        df["MD"]
        .to_numpy(
            dtype=float
        )
        >= 0
    )

    valid &= (
        df["INC"]
        .between(
            0,
            180,
        )
        .to_numpy()
    )

    # 允许 360°，
    # 后面统一转换成 0°
    valid &= (
        df["AZIM"]
        .between(
            0,
            360,
        )
        .to_numpy()
    )

    # 如果测井文件本身提供 TVD
    if "TVD" in df.columns:

        tvd_values = (
            df["TVD"]
            .to_numpy(
                dtype=float
            )
        )

        valid &= np.isfinite(
            tvd_values
        )

        valid &= (
            tvd_values
            >= 0
        )

    df = keep_rows(
        df,
        valid,
        "测井轨迹缺失或范围异常",
    )

    # ========================================================
    # 2. 删除重复 MD
    # ========================================================

    # 同一个 MD 出现多条记录时，
    # 不随意选择其中一条，
    # 而是将重复记录全部删除。
    df = keep_rows(
        df,
        ~df["MD"].duplicated(
            keep=False
        ),
        "重复 MD",
    )

    # 按 MD 排序
    df = (
        df.sort_values(
            "MD"
        )
        .reset_index(
            drop=True
        )
    )

    if df.empty:

        raise ValueError(
            "测井表清洗后没有有效记录"
        )

    # ========================================================
    # 3. AZIM 统一到 0~360°
    # ========================================================

    df["AZIM"] = (
        df["AZIM"]
        % 360.0
    )

    # ========================================================
    # 4. 如果没有 TVD，则计算 TVD
    # ========================================================

    if "TVD" not in df.columns:

        calculated_tvd = (
            calculate_tvd_min_curvature(
                df["MD"].to_numpy(),
                df["INC"].to_numpy(),
                df["AZIM"].to_numpy(),
            )
        )

        df.insert(
            1,
            "TVD",
            calculated_tvd,
        )

        print(
            "原测井表没有 TVD 列，"
            "已按最小曲率法计算"
        )

    # ========================================================
    # 5. 删除 AC / GR / DEN 异常记录
    # ========================================================

    curve_values = (
        df[
            [
                "AC",
                "GR",
                "DEN",
            ]
        ]
        .to_numpy(
            dtype=float
        )
    )

    # 首先必须是有限数值
    valid = np.isfinite(
        curve_values
    ).all(axis=1)

    # 然后检查正常范围
    for (
        column,
        (lower, upper),
    ) in LOG_RANGES.items():

        valid &= (
            df[column]
            .between(
                lower,
                upper,
            )
            .to_numpy()
        )

    df = keep_rows(
        df,
        valid,
        "AC、GR、DEN 缺失或异常",
    )

    if df.empty:

        raise ValueError(
            "AC、GR、DEN 清洗后"
            "没有有效测井记录"
        )

    return df


# ============================================================
# 录井数据清洗
# ============================================================

def clean_lithology(df):
    """
    清洗录井数据。

    Excel 格式：

        top_MD
        bottom_MD
        Lith
        geol_time
    """

    required_columns = [
        "top_MD",
        "bottom_MD",
        "Lith",
        "geol_time",
    ]

    require_columns(
        df,
        required_columns,
        "录井表",
    )

    # 深度转换为数值
    df = to_numeric(
        df,
        [
            "top_MD",
            "bottom_MD",
        ],
    )

    # 必要字段不能缺失
    valid = ~df[
        required_columns
    ].isna().any(
        axis=1
    )

    top = (
        df["top_MD"]
        .to_numpy(
            dtype=float
        )
    )

    bottom = (
        df["bottom_MD"]
        .to_numpy(
            dtype=float
        )
    )

    # 深度必须有效
    valid &= (
        np.isfinite(top)
        & np.isfinite(bottom)
    )

    valid &= (
        top >= 0
    )

    valid &= (
        bottom > top
    )

    df = keep_rows(
        df,
        valid,
        "录井层段缺失或范围异常",
    )

    # ========================================================
    # 文本处理
    # ========================================================

    df["Lith"] = (
        df["Lith"]
        .astype(str)
        .str.strip()
    )

    df["geol_time"] = (
        df["geol_time"]
        .astype(str)
        .str.strip()
    )

    valid_text = (
        df["Lith"].ne("")
        & df["geol_time"].ne("")
    )

    df = keep_rows(
        df,
        valid_text,
        "录井文本字段为空",
    )

    # 按顶部深度排序
    df = (
        df.sort_values(
            [
                "top_MD",
                "bottom_MD",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    if df.empty:

        raise ValueError(
            "录井表清洗后没有有效层段"
        )

    # ========================================================
    # 检查层段是否重叠
    # ========================================================

    top = (
        df["top_MD"]
        .to_numpy(
            dtype=float
        )
    )

    bottom = (
        df["bottom_MD"]
        .to_numpy(
            dtype=float
        )
    )

    if (
        top[1:]
        < bottom[:-1]
    ).any():

        raise ValueError(
            "录井层段存在重叠，"
            "请修正 Excel 后再导入"
        )

    return df


# ============================================================
# 录井数据与测井数据匹配
# ============================================================

def match_lithology(
    logging_df,
    lith_df,
):
    """
    根据测井 MD 匹配：

        Lith
        geol_time

    普通层段：

        top_MD <= MD < bottom_MD

    最后一个层段：

        top_MD <= MD <= bottom_MD
    """

    if lith_df.empty:

        raise ValueError(
            "录井表没有有效层段，"
            "无法进行匹配"
        )

    df = logging_df.copy()

    md = (
        df["MD"]
        .to_numpy(
            dtype=float
        )
    )

    top = (
        lith_df["top_MD"]
        .to_numpy(
            dtype=float
        )
    )

    bottom = (
        lith_df["bottom_MD"]
        .to_numpy(
            dtype=float
        )
    )

    # 找出每个 MD 对应的层段编号
    index = (
        np.searchsorted(
            top,
            md,
            side="right",
        )
        - 1
    )

    covered = np.zeros(
        len(df),
        dtype=bool,
    )

    lith = np.full(
        len(df),
        None,
        dtype=object,
    )

    geol_time = np.full(
        len(df),
        None,
        dtype=object,
    )

    # 有可能属于某个层段的位置
    positions = np.where(
        index >= 0
    )[0]

    layers = index[
        positions
    ]

    # ========================================================
    # 普通层段：
    #
    # top_MD <= MD < bottom_MD
    # ========================================================

    inside = (
        md[positions]
        < bottom[layers]
    )

    # ========================================================
    # 最后一层允许 MD == bottom_MD
    # ========================================================

    inside |= (
        (
            layers
            == len(top) - 1
        )
        & np.isclose(
            md[positions],
            bottom[layers],
            rtol=0.0,
            atol=1e-8,
        )
    )

    positions = positions[
        inside
    ]

    layers = index[
        positions
    ]

    covered[
        positions
    ] = True

    lith_values = (
        lith_df["Lith"]
        .to_numpy(
            dtype=object
        )
    )

    geol_values = (
        lith_df["geol_time"]
        .to_numpy(
            dtype=object
        )
    )

    lith[
        positions
    ] = lith_values[
        layers
    ]

    geol_time[
        positions
    ] = geol_values[
        layers
    ]

    # ========================================================
    # 所有有效测井点必须被录井层段覆盖
    # ========================================================

    if not covered.all():

        missing_md = md[
            ~covered
        ]

        preview = ", ".join(
            f"{float(value):.6g}"
            for value
            in missing_md[:20]
        )

        suffix = (
            "（仅列出前 20 个）"
            if len(
                missing_md
            ) > 20
            else ""
        )

        raise ValueError(
            "录井层段未覆盖全部有效测井深度点："
            f"共 {len(missing_md)} 个 MD 未匹配。"
            f"未覆盖 MD（m）："
            f"{preview}{suffix}。"
            "请检查录井范围、层间空档"
            "以及深度基准；"
            "本次不入库。"
        )

    # 写回测井 DataFrame
    df["Lith"] = lith
    df["geol_time"] = geol_time

    print(
        f"录井匹配完成："
        f"全部 {len(df)} 个有效测井点"
        "均已匹配 Lith 和 geol_time"
    )

    return df


# ============================================================
# 井身结构数据清洗
# ============================================================

def clean_casing(df):
    """
    清洗井身结构数据。

    Excel 格式：

        section_no
        MD
        TVD
        bit_size
        casing_size
        hanger_type

    注意：

        TVD 可以存在于原始文件中，
        但不写入数据库。

        井身结构最终只按照 MD 定位数据库行。
    """

    required_columns = [
        "section_no",
        "MD",
        "bit_size",
        "casing_size",
    ]

    require_columns(
        df,
        required_columns,
        "井身结构表",
    )

    numeric_columns = [
        "section_no",
        "MD",
        "bit_size",
        "casing_size",
    ]

    # TVD 如果存在，只做合法性检查
    if "TVD" in df.columns:

        numeric_columns.append(
            "TVD"
        )

    df = to_numeric(
        df,
        numeric_columns,
    )

    # ========================================================
    # 必要数值字段检查
    # ========================================================

    values = (
        df[
            required_columns
        ]
        .to_numpy(
            dtype=float
        )
    )

    valid = np.isfinite(
        values
    ).all(axis=1)

    # section_no > 0
    valid &= (
        df["section_no"]
        .to_numpy(
            dtype=float
        )
        > 0
    )

    # SQLite INTEGER 范围保护
    valid &= (
        df["section_no"]
        .to_numpy(
            dtype=float
        )
        < 2 ** 63
    )

    # section_no 必须是整数
    valid &= np.isclose(
        (
            df["section_no"]
            .to_numpy(
                dtype=float
            )
            % 1
        ),
        0.0,
        rtol=0.0,
        atol=1e-10,
    )

    # MD >= 0
    valid &= (
        df["MD"]
        .to_numpy(
            dtype=float
        )
        >= 0
    )

    # bit_size > 0
    valid &= (
        df["bit_size"]
        .to_numpy(
            dtype=float
        )
        > 0
    )

    # casing_size > 0
    valid &= (
        df["casing_size"]
        .to_numpy(
            dtype=float
        )
        > 0
    )

    # 套管尺寸必须小于井眼尺寸
    valid &= (
        df["casing_size"]
        .to_numpy(
            dtype=float
        )
        <
        df["bit_size"]
        .to_numpy(
            dtype=float
        )
    )

    # 如果存在 TVD，只进行合理性检查
    if "TVD" in df.columns:

        tvd_values = (
            df["TVD"]
            .to_numpy(
                dtype=float
            )
        )

        valid &= np.isfinite(
            tvd_values
        )

        valid &= (
            tvd_values
            >= 0
        )

    df = keep_rows(
        df,
        valid,
        "井身结构缺失或范围异常",
    )

    if df.empty:

        raise ValueError(
            "井身结构表清洗后没有有效记录"
        )

    # ========================================================
    # section_no 不允许重复
    # ========================================================

    if (
        df["section_no"]
        .duplicated()
        .any()
    ):

        raise ValueError(
            "井身结构表存在重复 section_no，"
            "本次不入库"
        )

    # ========================================================
    # 同一个 MD 不允许出现多个井身结构记录
    # ========================================================

    if (
        df["MD"]
        .duplicated()
        .any()
    ):

        raise ValueError(
            "井身结构表存在重复 MD，"
            "本次不入库"
        )

    # section_no 转整数
    df["section_no"] = (
        df["section_no"]
        .astype("int64")
    )

    # ========================================================
    # hanger_type
    # ========================================================

    if "hanger_type" not in df.columns:

        df["hanger_type"] = None

    else:

        df["hanger_type"] = (
            df["hanger_type"]
            .astype("string")
            .str.strip()
        )

        df["hanger_type"] = (
            df["hanger_type"]
            .where(
                df["hanger_type"]
                .notna(),
                None,
            )
        )

    return (
        df.sort_values(
            "MD"
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# 检查 MD 是否属于数据库 0.01 m 网格
# ============================================================

def filter_md_grid_points(
    df,
    label,
):
    """
    只保留属于数据库 0.01 m 网格的 MD。

    例如：

        500.00   保留
        500.01   保留
        500.10   保留

        500.003  删除
        500.015  删除
        500.123  删除

    不插值。
    不把真实的非网格 MD 四舍五入到网格。

    这里只允许消除计算机浮点表示造成的极小误差。
    """

    if df.empty:
        return df.copy()

    md = (
        df["MD"]
        .to_numpy(
            dtype=float
        )
    )

    # 转换成厘米单位
    scaled = (
        md * 100.0
    )

    # 最近的整数厘米
    nearest = np.rint(
        scaled
    )

    # 只允许极小浮点误差
    on_grid = np.isclose(
        scaled,
        nearest,
        rtol=0.0,
        atol=1e-7,
    )

    result = (
        df.loc[
            on_grid
        ]
        .copy()
    )

    # 使用和数据库网格完全相同的生成方式
    result.loc[
        :,
        "MD",
    ] = (
        nearest[
            on_grid
        ]
        / 100.0
    )

    result = (
        result.reset_index(
            drop=True
        )
    )

    print(
        f"{label} MD 网格检查："
        f"保留 {len(result)} 行，"
        f"跳过 "
        f"{int((~on_grid).sum())} "
        "行非 0.01 m 网格数据"
    )

    return result


def round_logging_md(df):
    """测井 MD 按传统四舍五入保留两位小数，不删除、不插值、不补点。"""
    result = df.copy()

    original_md = result["MD"].to_numpy(dtype=float)
    rounded_md = [
        float(Decimal(str(md)).quantize(MD_STEP, rounding=ROUND_HALF_UP))
        for md in original_md
    ]

    result["MD"] = rounded_md
    changed = int(np.count_nonzero(original_md != np.asarray(rounded_md, dtype=float)))

    print(
        f"测井数据 MD 四舍五入："
        f"调整 {changed} 行，保留 {len(result)} 行"
    )

    return result.reset_index(drop=True)


# ============================================================
# 最大 MD 转成数据库网格索引
# ============================================================

def max_md_to_index(
    max_md,
):
    """
    将测井最大 MD 向上覆盖到最近的 0.01 m。

    例如：

        1500.000 -> 1500.00
        1500.003 -> 1500.01
        1500.019 -> 1500.02
    """

    value = Decimal(
        str(max_md)
    )

    if value < 0:

        raise ValueError(
            "最大 MD 不能小于 0"
        )

    return int(
        (
            value
            / MD_STEP
        )
        .to_integral_value(
            rounding=ROUND_CEILING
        )
    )


# ============================================================
# 【7】数据库写入：与 create_NeighborWellDB.py 的一井一表结构一致
# ============================================================

def quote_identifier(name):
    """安全引用中文井号及其他 SQLite 标识符。"""
    return db_builder._quote_identifier(name)


def create_md_grid(conn, well_id, max_md):
    """
    在已经开始的数据库事务中建立 / 替换指定井表。

    井表结构统一调用建库模块，不在这里重复定义数据字段。
    事务提交之前，任何失败都会回滚，包括恢复被替换的旧井表。
    """
    well_id = db_builder._normalize_well_id(well_id)
    max_index = max_md_to_index(max_md)
    quoted_table = quote_identifier(well_id)

    # 防止把 A01 和 a01 当成不同的 SQLite 井表。
    db_builder._check_table_name_conflict(conn, well_id)

    # SQLite 的 DROP / CREATE 在显式事务中能够一起回滚。
    conn.execute(f"DROP TABLE IF EXISTS {quoted_table}")
    db_builder._create_empty_well_table(conn, well_id)

    insert_sql = f"INSERT INTO {quoted_table} (MD) VALUES (?)"

    # 逐点生成 MD，不需要额外批次参数，也无需提前生成大列表。
    grid_points = (
        (float(Decimal(i) * MD_STEP),)
        for i in range(max_index + 1)
    )
    conn.executemany(insert_sql, grid_points)

    return max_index


def check_database_schema(conn, well_id):
    """检查指定井表，而非旧的统一数据表。"""
    quoted_table = quote_identifier(well_id)
    columns = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({quoted_table})")
    }
    required = {"MD", *LOGGING_DB_FIELDS, *CASING_DB_FIELDS}
    missing = sorted(required - columns)
    if missing:
        raise ValueError(
            f"井表 {well_id} 缺少字段：" + ", ".join(missing)
        )


def update_logging_data(conn, well_id, df):
    """
    测井数据及已匹配的录井属性，按 MD 写入当前井表。

    只更新：TVD、INC、AZIM、AC、GR、DEN、Lith、geol_time。
    不修改其他井；不插值；不填充没有原始数据的网格点。
    """
    quoted_table = quote_identifier(well_id)
    sql = f"""
        UPDATE {quoted_table}
        SET TVD = ?, INC = ?, AZIM = ?, AC = ?,
            GR = ?, DEN = ?, Lith = ?, geol_time = ?
        WHERE MD = ?
    """
    # 直接逐条生成要写入的记录；executemany 支持迭代器。
    records = (
        (
            float(row.TVD),
            float(row.INC),
            float(row.AZIM),
            float(row.AC),
            float(row.GR),
            float(row.DEN),
            str(row.Lith),
            str(row.geol_time),
            float(row.MD),
        )
        for row in df.itertuples(index=False)
    )
    conn.executemany(sql, records)


def update_casing_data(conn, well_id, df, max_grid_md):
    """
    井身结构只按其自身 MD 写入 section_no、bit_size、
    casing_size、hanger_type；不覆盖测井计算所得 TVD。
    """
    if df.empty:
        return 0, 0

    # 井身结构超出测井最大深度的记录不入库。
    in_range = df["MD"].to_numpy(dtype=float) <= max_grid_md + 1e-10
    skipped_outside = int((~in_range).sum())
    df = df.loc[in_range].copy().reset_index(drop=True)

    # 严格使用数据库的 0.01 m 网格，非网格 MD 直接跳过。
    df = filter_md_grid_points(df, "井身结构")
    quoted_table = quote_identifier(well_id)
    sql = f"""
        UPDATE {quoted_table}
        SET section_no = ?, bit_size = ?,
            casing_size = ?, hanger_type = ?
        WHERE MD = ?
    """
    # 不积累批次，逐条生成参数；执行完成后以筛选后行数统计。
    def records():
        for row in df.itertuples(index=False):
            hanger_type = row.hanger_type
            if pd.isna(hanger_type):
                hanger_type = None
            elif hanger_type is not None:
                hanger_type = str(hanger_type)

            yield (
                int(row.section_no),
                float(row.bit_size),
                float(row.casing_size),
                hanger_type,
                float(row.MD),
            )

    conn.executemany(sql, records())
    return len(df), skipped_outside


# ============================================================
# 主导入函数
# ============================================================

def import_neighbor_data(
    well_id,
    logging_file,
    lith_file,
    casing_file,
):
    """
    邻井数据导入。

    完整处理流程：

        1. 读取原始测井数据
        2. 根据原始测井 MD 最大值确定数据库终深
        3. 清洗测井数据
        4. 删除 AC / GR / DEN 异常记录
        5. 清洗录井数据
        6. 按 MD 区间给测井数据匹配
           Lith / geol_time
        7. 清洗井身结构数据
        8. 井身结构不与测井匹配
        9. 测井 MD 四舍五入至 0.01 m 网格
       10. 建立该井 0.01 m MD 数据库网格
       11. 测井数据写入对应 MD 行
       12. 井身结构按照自身 MD 写入对应行

    整个过程：
        不插值
        不补测井数据
        仅在入库前将测井 MD 四舍五入至两位小数
    """

    # ========================================================
    # 井号检查
    # ========================================================

    if (
        not isinstance(
            well_id,
            str,
        )
        or not well_id.strip()
    ):

        raise ValueError(
            "井号必须是非空字符串"
        )

    well_id = (
        well_id.strip()
    )

    print(
        f"当前导入井号："
        f"{well_id}"
    )

    # ========================================================
    # 1. 读取三类数据
    # ========================================================

    logging_raw = read_table(
        logging_file,
        "测井表",
    )

    lith_raw = read_table(
        lith_file,
        "录井表",
    )

    casing_raw = read_table(
        casing_file,
        "井身结构表",
    )

    # ========================================================
    # 2. 获取原始测井最大 MD
    # ========================================================

    max_logging_md = (
        get_logging_max_md(
            logging_raw
        )
    )

    # ========================================================
    # 3. 测井数据清洗
    # ========================================================

    logging_df = clean_logging(
        logging_raw
    )

    # ========================================================
    # 4. 录井数据清洗
    # ========================================================

    lith_df = clean_lithology(
        lith_raw
    )

    # ========================================================
    # 5. 录井匹配到测井数据
    #
    # 添加：
    #     Lith
    #     geol_time
    # ========================================================

    logging_df = (
        match_lithology(
            logging_df,
            lith_df,
        )
    )

    # ========================================================
    # 6. 清洗井身结构
    #
    # 不与测井数据进行匹配
    # ========================================================

    casing_df = clean_casing(
        casing_raw
    )

    # ========================================================
    # 7. 测井 MD 四舍五入至数据库 0.01 m 网格
    # ========================================================

    logging_df = round_logging_md(logging_df)

    # ========================================================
    # 8. 创建 / 替换井表，并在同一事务内写入三类原始数据
    # ========================================================

    # connection.py 的 get_connection() 只连接已有数据库；
    # 因此第一次使用时先由建库模块创建数据库文件。
    if not DB_PATH.is_file():
        db_builder.create_database()

    conn = get_connection()
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")

            # 【8.1】以 WELL_ID 作为表名；创建该井的 0.01 m 网格。
            # 重导入同井时整井替换，包括清除旧的计算结果。
            max_index = create_md_grid(
                conn, well_id, max_logging_md
            )
            max_grid_md = max_index / 100.0

            # 【8.2】确认该井表字段与输入模块一致。
            check_database_schema(conn, well_id)

            # 【8.3】写入测井、录井匹配后的数据。
            update_logging_data(conn, well_id, logging_df)

            # 【8.4】井身结构按自己的 MD 写入，不覆盖 TVD。
            casing_count, casing_outside = update_casing_data(
                conn, well_id, casing_df, max_grid_md
            )
    finally:
        conn.close()

    # ========================================================
    # 返回导入结果
    # ========================================================

    result = {

        "well_id":
            well_id,

        "max_logging_md":
            max_logging_md,

        "max_grid_md":
            max_grid_md,

        "grid_count":
            max_index + 1,

        "logging_count":
            len(logging_df),

        "casing_count":
            casing_count,

        "casing_outside_count":
            casing_outside,
    }

    print(
        "入库完成："
        f"数据库 MD "
        f"0.00 ~ {max_grid_md:.2f} m，"
        f"共 {max_index + 1} 个网格点；"
        f"测井数据写入 "
        f"{len(logging_df)} 行；"
        f"井身结构写入 "
        f"{casing_count} 行"
    )

    if casing_outside:

        print(
            f"井身结构中有 "
            f"{casing_outside} 行"
            "超过测井最大深度，"
            "未写入数据库"
        )

    return result


# ============================================================
# 程序入口
# ============================================================

if __name__ == "__main__":

    try:

        import_neighbor_data(
            WELL_ID,
            CEJING_FILE,
            LUJING_FILE,
            STRUCTURE_FILE,
        )

    except Exception as exc:

        print(
            f"导入失败：{exc}"
        )

        raise SystemExit(
            1
        ) from exc
