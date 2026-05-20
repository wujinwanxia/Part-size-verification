"""
机械图纸零件尺寸处理与强度校核工具
批量处理机械图纸零件尺寸，进行强度校核计算
"""

import json
import csv
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from enum import Enum
from abc import ABC, abstractmethod
import math


class LoadType(Enum):
    """载荷类型"""
    TENSION = "tension"           # 拉伸
    COMPRESSION = "compression"   # 压缩
    SHEAR = "shear"               # 剪切
    BENDING = "bending"           # 弯曲
    TORSION = "torsion"           # 扭转
    COMBINED = "combined"         # 组合载荷


class MaterialType(Enum):
    """材料类型"""
    STEEL = "steel"
    ALUMINUM = "aluminum"
    CAST_IRON = "cast_iron"
    COPPER = "copper"
    TITANIUM = "titanium"
    CUSTOM = "custom"


@dataclass
class MaterialProperties:
    """材料力学性能"""
    name: str
    material_type: str
    density: float
    yield_strength: float
    ultimate_strength: float
    youngs_modulus: float
    poissons_ratio: float
    shear_modulus: float
    fatigue_limit: Optional[float] = None

    def get_allowable_stress(self, safety_factor: float = 1.5, use_yield: bool = True) -> float:
        """计算许用应力"""
        if use_yield:
            return self.yield_strength / safety_factor
        else:
            return self.ultimate_strength / (safety_factor * 1.5)


class MaterialDatabase:
    """材料数据库"""

    MATERIALS: Dict[str, MaterialProperties] = {
        "Q235": MaterialProperties(
            name="Q235碳素结构钢",
            material_type="steel",
            density=7850,
            yield_strength=235,
            ultimate_strength=375,
            youngs_modulus=206,
            poissons_ratio=0.3,
            shear_modulus=79,
            fatigue_limit=165
        ),
        "Q345": MaterialProperties(
            name="Q345低合金高强度结构钢",
            material_type="steel",
            density=7850,
            yield_strength=345,
            ultimate_strength=490,
            youngs_modulus=206,
            poissons_ratio=0.3,
            shear_modulus=79,
            fatigue_limit=200
        ),
        "45钢": MaterialProperties(
            name="45号优质碳素结构钢",
            material_type="steel",
            density=7850,
            yield_strength=355,
            ultimate_strength=600,
            youngs_modulus=206,
            poissons_ratio=0.3,
            shear_modulus=79,
            fatigue_limit=210
        ),
        "40Cr": MaterialProperties(
            name="40Cr合金结构钢",
            material_type="steel",
            density=7850,
            yield_strength=785,
            ultimate_strength=980,
            youngs_modulus=206,
            poissons_ratio=0.3,
            shear_modulus=79,
            fatigue_limit=350
        ),
        "6061-T6": MaterialProperties(
            name="6061-T6铝合金",
            material_type="aluminum",
            density=2700,
            yield_strength=276,
            ultimate_strength=310,
            youngs_modulus=69,
            poissons_ratio=0.33,
            shear_modulus=26,
            fatigue_limit=95
        ),
        "7075-T6": MaterialProperties(
            name="7075-T6铝合金",
            material_type="aluminum",
            density=2810,
            yield_strength=503,
            ultimate_strength=572,
            youngs_modulus=72,
            poissons_ratio=0.33,
            shear_modulus=27,
            fatigue_limit=160
        ),
        "HT250": MaterialProperties(
            name="灰铸铁HT250",
            material_type="cast_iron",
            density=7200,
            yield_strength=165,
            ultimate_strength=250,
            youngs_modulus=130,
            poissons_ratio=0.25,
            shear_modulus=52,
            fatigue_limit=70
        ),
        "H62": MaterialProperties(
            name="H62黄铜",
            material_type="copper",
            density=8430,
            yield_strength=200,
            ultimate_strength=330,
            youngs_modulus=100,
            poissons_ratio=0.34,
            shear_modulus=38,
            fatigue_limit=120
        ),
        "TC4": MaterialProperties(
            name="TC4钛合金",
            material_type="titanium",
            density=4500,
            yield_strength=880,
            ultimate_strength=950,
            youngs_modulus=110,
            poissons_ratio=0.34,
            shear_modulus=44,
            fatigue_limit=350
        ),
    }

    @classmethod
    def get_material(cls, material_code: str) -> Optional[MaterialProperties]:
        """获取材料属性"""
        return cls.MATERIALS.get(material_code)

    @classmethod
    def add_custom_material(cls, code: str, material: MaterialProperties):
        """添加自定义材料"""
        cls.MATERIALS[code] = material

    @classmethod
    def list_materials(cls) -> List[str]:
        """列出所有可用材料"""
        return list(cls.MATERIALS.keys())


@dataclass
class GeometryDimensions:
    """几何尺寸"""
    length: Optional[float] = None
    width: Optional[float] = None
    height: Optional[float] = None
    thickness: Optional[float] = None
    diameter: Optional[float] = None
    inner_diameter: Optional[float] = None
    radius: Optional[float] = None
    web_thickness: Optional[float] = None
    flange_width: Optional[float] = None
    flange_thickness: Optional[float] = None
    bolt_diameter: Optional[float] = None
    bolt_count: Optional[int] = None
    bolt_circle_diameter: Optional[float] = None


@dataclass
class LoadCondition:
    """载荷条件"""
    load_type: LoadType
    force: float
    moment: Optional[float] = None
    torque: Optional[float] = None
    area: Optional[float] = None
    location: str = "center"


@dataclass
class SectionProperties:
    """截面特性"""
    area: float
    moment_of_inertia_x: float
    moment_of_inertia_y: float
    section_modulus_x: float
    section_modulus_y: float
    polar_moment_of_inertia: float
    radius_of_gyration_x: float
    radius_of_gyration_y: float


class PartGeometry(ABC):
    """零件几何形状基类"""

    @abstractmethod
    def calculate_section_properties(self) -> SectionProperties:
        pass

    @abstractmethod
    def get_stress_concentration_factor(self, geometry_type: str) -> float:
        pass


class CircularSection(PartGeometry):
    """圆形截面"""

    def __init__(self, diameter: float, inner_diameter: Optional[float] = None):
        self.diameter = diameter
        self.inner_diameter = inner_diameter

    @property
    def outer_radius(self) -> float:
        return self.diameter / 2

    @property
    def inner_radius(self) -> float:
        return (self.inner_diameter or 0) / 2

    @property
    def wall_thickness(self) -> float:
        return (self.diameter - (self.inner_diameter or 0)) / 2

    def calculate_section_properties(self) -> SectionProperties:
        r_o = self.outer_radius
        r_i = self.inner_radius

        area = math.pi * (r_o**2 - r_i**2)
        I_x = math.pi / 4 * (r_o**4 - r_i**4)
        I_y = I_x
        Z_x = I_x / r_o
        Z_y = Z_x
        J = math.pi / 2 * (r_o**4 - r_i**4)
        r_x = math.sqrt(I_x / area)
        r_y = r_x

        return SectionProperties(
            area=area,
            moment_of_inertia_x=I_x,
            moment_of_inertia_y=I_y,
            section_modulus_x=Z_x,
            section_modulus_y=Z_y,
            polar_moment_of_inertia=J,
            radius_of_gyration_x=r_x,
            radius_of_gyration_y=r_y
        )

    def get_stress_concentration_factor(self, geometry_type: str) -> float:
        factors = {
            "shoulder_fillet": 2.0,
            "keyway": 2.5,
            "thread": 3.0,
            "step": 1.5,
            "hole": 3.0,
            "none": 1.0
        }
        return factors.get(geometry_type, 1.0)


class RectangularSection(PartGeometry):
    """矩形截面"""

    def __init__(self, width: float, height: float, thickness: Optional[float] = None):
        self.width = width
        self.height = height
        self.thickness = thickness

    def calculate_section_properties(self) -> SectionProperties:
        b = self.width
        h = self.height

        if self.thickness:
            b_inner = b - 2 * self.thickness
            h_inner = h - 2 * self.thickness
            area = b * h - b_inner * h_inner
            I_x = (b * h**3 - b_inner * h_inner**3) / 12
            I_y = (h * b**3 - h_inner * b_inner**3) / 12
        else:
            area = b * h
            I_x = b * h**3 / 12
            I_y = h * b**3 / 12

        Z_x = I_x / (h / 2)
        Z_y = I_y / (b / 2)
        J = I_x + I_y
        r_x = math.sqrt(I_x / area)
        r_y = math.sqrt(I_y / area)

        return SectionProperties(
            area=area,
            moment_of_inertia_x=I_x,
            moment_of_inertia_y=I_y,
            section_modulus_x=Z_x,
            section_modulus_y=Z_y,
            polar_moment_of_inertia=J,
            radius_of_gyration_x=r_x,
            radius_of_gyration_y=r_y
        )

    def get_stress_concentration_factor(self, geometry_type: str) -> float:
        factors = {
            "fillet": 1.5,
            "step": 2.0,
            "hole": 2.5,
            "notch": 3.0,
            "none": 1.0
        }
        return factors.get(geometry_type, 1.0)


class ISection(PartGeometry):
    """工字形截面"""

    def __init__(self, height: float, flange_width: float, web_thickness: float,
                 flange_thickness: float):
        self.height = height
        self.flange_width = flange_width
        self.web_thickness = web_thickness
        self.flange_thickness = flange_thickness

    def calculate_section_properties(self) -> SectionProperties:
        h = self.height
        b = self.flange_width
        t_w = self.web_thickness
        t_f = self.flange_thickness

        area = 2 * b * t_f + (h - 2 * t_f) * t_w
        I_x = (b * h**3 - (b - t_w) * (h - 2 * t_f)**3) / 12
        I_y = (2 * t_f * b**3 + (h - 2 * t_f) * t_w**3) / 12
        Z_x = I_x / (h / 2)
        Z_y = I_y / (b / 2)
        J = I_x + I_y
        r_x = math.sqrt(I_x / area)
        r_y = math.sqrt(I_y / area)

        return SectionProperties(
            area=area,
            moment_of_inertia_x=I_x,
            moment_of_inertia_y=I_y,
            section_modulus_x=Z_x,
            section_modulus_y=Z_y,
            polar_moment_of_inertia=J,
            radius_of_gyration_x=r_x,
            radius_of_gyration_y=r_y
        )

    def get_stress_concentration_factor(self, geometry_type: str) -> float:
        factors = {
            "weld": 1.5,
            "hole": 2.0,
            "fillet": 1.3,
            "none": 1.0
        }
        return factors.get(geometry_type, 1.0)


@dataclass
class MechanicalPart:
    """机械零件"""
    part_id: str
    part_name: str
    material_code: str
    geometry_type: str
    dimensions: GeometryDimensions
    loads: List[LoadCondition] = field(default_factory=list)
    geometry_object: Optional[PartGeometry] = None
    safety_factor: float = 1.5

    def __post_init__(self):
        self._create_geometry_object()

    def _create_geometry_object(self):
        """根据几何类型创建几何对象"""
        dim = self.dimensions

        if self.geometry_type == "circular":
            self.geometry_object = CircularSection(
                diameter=dim.diameter,
                inner_diameter=dim.inner_diameter
            )
        elif self.geometry_type == "rectangular":
            self.geometry_object = RectangularSection(
                width=dim.width,
                height=dim.height,
                thickness=dim.thickness
            )
        elif self.geometry_type == "i_section":
            self.geometry_object = ISection(
                height=dim.height,
                flange_width=dim.flange_width,
                web_thickness=dim.web_thickness,
                flange_thickness=dim.flange_thickness
            )

    def get_section_properties(self) -> SectionProperties:
        """获取截面特性"""
        if self.geometry_object:
            return self.geometry_object.calculate_section_properties()
        raise ValueError("几何对象未初始化")

    def get_material_properties(self) -> MaterialProperties:
        """获取材料属性"""
        material = MaterialDatabase.get_material(self.material_code)
        if not material:
            raise ValueError(f"未找到材料: {self.material_code}")
        return material

    def add_load(self, load: LoadCondition):
        """添加载荷"""
        self.loads.append(load)


class StrengthCalculator:
    """强度计算器"""

    @staticmethod
    def calculate_normal_stress(force: float, area: float) -> float:
        """计算正应力"""
        return force / area

    @staticmethod
    def calculate_bending_stress(moment: float, section_modulus: float) -> float:
        """计算弯曲应力"""
        return moment / section_modulus

    @staticmethod
    def calculate_shear_stress(force: float, area: float) -> float:
        """计算剪切应力"""
        return force / area

    @staticmethod
    def calculate_torsion_stress(torque: float, polar_moment: float, radius: float) -> float:
        """计算扭转应力"""
        return torque * radius / polar_moment

    @staticmethod
    def calculate_equivalent_stress(normal: float, shear: float,
                                    theory: str = "tresca") -> float:
        """计算相当应力"""
        if theory.lower() == "tresca":
            return math.sqrt(normal**2 + 4 * shear**2)
        elif theory.lower() == "mises":
            return math.sqrt(normal**2 + 3 * shear**2)
        else:
            raise ValueError(f"不支持的强度理论: {theory}")

    @staticmethod
    def calculate_deflection_point_load(force: float, length: float,
                                       e_modulus: float,
                                       moment_of_inertia: float) -> float:
        """计算点载荷下的最大挠度（简支梁）"""
        return force * length**3 / (48 * e_modulus * moment_of_inertia)

    @staticmethod
    def calculate_deflection_uniform_load(uniform_load: float, length: float,
                                         e_modulus: float,
                                         moment_of_inertia: float) -> float:
        """计算均布载荷下的最大挠度（简支梁）"""
        return 5 * uniform_load * length**4 / (384 * e_modulus * moment_of_inertia)


@dataclass
class StrengthCheckResult:
    """强度校核结果"""
    part_id: str
    part_name: str
    load_type: LoadType

    max_normal_stress: float
    max_shear_stress: float
    equivalent_stress: float
    allowable_stress: float

    safety_factor: float
    is_safe: bool
    utilization_ratio: float

    stress_distribution: Dict[str, float] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)

    deflection: Optional[float] = None
    deflection_allowable: Optional[float] = None
    deflection_safe: bool = True

    failure_mode: str = ""


class BatchStrengthChecker:
    """批量强度校核器"""

    def __init__(self):
        self.parts: List[MechanicalPart] = []
        self.results: List[StrengthCheckResult] = []

    def add_part(self, part: MechanicalPart):
        """添加零件"""
        self.parts.append(part)

    def load_parts_from_json(self, file_path: str) -> int:
        """从JSON文件加载零件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        count = 0
        for item in data.get('parts', []):
            dims = GeometryDimensions(**item.get('dimensions', {}))

            loads = []
            for load_data in item.get('loads', []):
                load_type = LoadType(load_data['load_type'])
                loads.append(LoadCondition(
                    load_type=load_type,
                    force=load_data.get('force', 0),
                    moment=load_data.get('moment'),
                    torque=load_data.get('torque'),
                    area=load_data.get('area'),
                    location=load_data.get('location', 'center')
                ))

            part = MechanicalPart(
                part_id=item['part_id'],
                part_name=item['part_name'],
                material_code=item['material_code'],
                geometry_type=item['geometry_type'],
                dimensions=dims,
                loads=loads,
                safety_factor=item.get('safety_factor', 1.5)
            )

            self.add_part(part)
            count += 1

        return count

    def load_parts_from_csv(self, file_path: str) -> int:
        """从CSV文件加载零件"""
        count = 0
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                dims = GeometryDimensions(
                    length=float(row.get('length', 0)) if row.get('length') else None,
                    width=float(row.get('width', 0)) if row.get('width') else None,
                    height=float(row.get('height', 0)) if row.get('height') else None,
                    thickness=float(row.get('thickness', 0)) if row.get('thickness') else None,
                    diameter=float(row.get('diameter', 0)) if row.get('diameter') else None,
                    inner_diameter=float(row.get('inner_diameter', 0)) if row.get('inner_diameter') else None,
                    radius=float(row.get('radius', 0)) if row.get('radius') else None,
                    web_thickness=float(row.get('web_thickness', 0)) if row.get('web_thickness') else None,
                    flange_width=float(row.get('flange_width', 0)) if row.get('flange_width') else None,
                    flange_thickness=float(row.get('flange_thickness', 0)) if row.get('flange_thickness') else None,
                    bolt_diameter=float(row.get('bolt_diameter', 0)) if row.get('bolt_diameter') else None,
                    bolt_count=int(row.get('bolt_count', 0)) if row.get('bolt_count') else None,
                    bolt_circle_diameter=float(row.get('bolt_circle_diameter', 0)) if row.get('bolt_circle_diameter') else None
                )

                loads = []
                if row.get('force'):
                    load_type = LoadType(row.get('load_type', 'tension'))
                    loads.append(LoadCondition(
                        load_type=load_type,
                        force=float(row.get('force', 0)),
                        moment=float(row.get('moment', 0)) if row.get('moment') else None,
                        torque=float(row.get('torque', 0)) if row.get('torque') else None,
                        area=float(row.get('area', 0)) if row.get('area') else None,
                        location=row.get('load_location', 'center')
                    ))

                part = MechanicalPart(
                    part_id=row['part_id'],
                    part_name=row['part_name'],
                    material_code=row['material_code'],
                    geometry_type=row['geometry_type'],
                    dimensions=dims,
                    loads=loads,
                    safety_factor=float(row.get('safety_factor', 1.5))
                )

                self.add_part(part)
                count += 1

        return count

    def check_strength(self, part: MechanicalPart) -> List[StrengthCheckResult]:
        """对零件进行强度校核"""
        results = []
        material = part.get_material_properties()
        section = part.get_section_properties()
        allowable = material.get_allowable_stress(part.safety_factor)

        for load in part.loads:
            normal_stress = 0.0
            shear_stress = 0.0
            max_stress = 0.0
            stress_dist = {}
            recommendations = []

            if load.load_type in [LoadType.TENSION, LoadType.COMPRESSION]:
                area = load.area if load.area else section.area
                normal_stress = abs(StrengthCalculator.calculate_normal_stress(load.force, area))
                max_stress = normal_stress
                stress_dist['σ'] = normal_stress

                if load.load_type == LoadType.COMPRESSION:
                    if part.dimensions.length and part.dimensions.length > 10 * (part.dimensions.diameter or part.dimensions.width or 10):
                        slenderness = part.dimensions.length / (section.radius_of_gyration_x)
                        if slenderness > 100:
                            recommendations.append("需考虑压杆稳定问题")
                            normal_stress *= 1.2

            elif load.load_type == LoadType.SHEAR:
                area = load.area if load.area else section.area
                shear_stress = abs(StrengthCalculator.calculate_shear_stress(load.force, area))
                max_stress = shear_stress
                stress_dist['τ'] = shear_stress

            elif load.load_type == LoadType.BENDING:
                if load.moment:
                    bending_stress = StrengthCalculator.calculate_bending_stress(
                        load.moment, section.section_modulus_x
                    )
                    normal_stress = abs(bending_stress)
                    max_stress = normal_stress
                    stress_dist['σ_b'] = normal_stress

                    shear_stress = abs(load.force / section.area) * 0.5
                    stress_dist['τ_s'] = shear_stress

                    if part.dimensions.length:
                        deflection = StrengthCalculator.calculate_deflection_point_load(
                            load.force,
                            part.dimensions.length,
                            material.youngs_modulus * 1000,
                            section.moment_of_inertia_x
                        )
                        deflection_allowable = part.dimensions.length / 300

            elif load.load_type == LoadType.TORSION:
                if load.torque:
                    radius = (part.dimensions.diameter or part.dimensions.width) / 2
                    torsion_stress = StrengthCalculator.calculate_torsion_stress(
                        load.torque,
                        section.polar_moment_of_inertia,
                        radius
                    )
                    shear_stress = abs(torsion_stress)
                    max_stress = shear_stress
                    stress_dist['τ_t'] = shear_stress

            elif load.load_type == LoadType.COMBINED:
                if load.force and load.moment:
                    area = load.area if load.area else section.area
                    normal_stress = abs(StrengthCalculator.calculate_normal_stress(load.force, area))
                    bending_stress = StrengthCalculator.calculate_bending_stress(
                        load.moment, section.section_modulus_x
                    )
                    total_normal = normal_stress + abs(bending_stress)
                    max_stress = total_normal
                    stress_dist['σ_n'] = normal_stress
                    stress_dist['σ_b'] = abs(bending_stress)
                    stress_dist['σ_total'] = total_normal

            if max_stress > 0 and shear_stress > 0:
                equivalent = StrengthCalculator.calculate_equivalent_stress(
                    normal_stress, shear_stress, "mises"
                )
            else:
                equivalent = max_stress

            safety_factor_calc = allowable / equivalent if equivalent > 0 else float('inf')
            is_safe = safety_factor_calc >= part.safety_factor
            utilization = (equivalent / allowable * 100) if allowable > 0 else 0

            if not is_safe:
                recommendations.append(f"安全系数不足 (实际: {safety_factor_calc:.2f}, 要求: {part.safety_factor})")
                if utilization > 100:
                    recommendations.append(f"利用率过高 ({utilization:.1f}%), 建议增大截面尺寸")
                if normal_stress > shear_stress * 2:
                    recommendations.append("主要失效模式: 屈服失效, 考虑提高材料强度等级")
                else:
                    recommendations.append("主要失效模式: 剪切失效, 考虑增加剪切面积")
            else:
                recommendations.append(f"强度满足要求, 安全系数: {safety_factor_calc:.2f}")
                if utilization < 50:
                    recommendations.append("利用率偏低, 可考虑优化设计以减轻重量")

            if load.load_type == LoadType.TENSION:
                failure_mode = "拉伸屈服/断裂"
            elif load.load_type == LoadType.COMPRESSION:
                failure_mode = "压缩屈服/屈曲失稳"
            elif load.load_type == LoadType.SHEAR:
                failure_mode = "剪切破坏"
            elif load.load_type == LoadType.BENDING:
                failure_mode = "弯曲屈服/过大变形"
            elif load.load_type == LoadType.TORSION:
                failure_mode = "扭转变形/剪切破坏"
            else:
                failure_mode = "组合失效"

            result = StrengthCheckResult(
                part_id=part.part_id,
                part_name=part.part_name,
                load_type=load.load_type,
                max_normal_stress=normal_stress,
                max_shear_stress=shear_stress,
                equivalent_stress=equivalent,
                allowable_stress=allowable,
                safety_factor=safety_factor_calc,
                is_safe=is_safe,
                utilization_ratio=utilization,
                stress_distribution=stress_dist,
                recommendations=recommendations,
                failure_mode=failure_mode
            )

            results.append(result)

        return results

    def run_batch_check(self) -> List[StrengthCheckResult]:
        """批量执行强度校核"""
        self.results = []
        for part in self.parts:
            results = self.check_strength(part)
            self.results.extend(results)
        return self.results

    def generate_report(self, output_path: str, format: str = "json"):
        """生成校核报告"""
        if format.lower() == "json":
            self._generate_json_report(output_path)
        elif format.lower() == "csv":
            self._generate_csv_report(output_path)
        elif format.lower() == "txt":
            self._generate_txt_report(output_path)
        else:
            raise ValueError(f"不支持的报告格式: {format}")

    def _generate_json_report(self, output_path: str):
        """生成JSON格式报告"""
        report = {
            "report_info": {
                "tool_name": "机械图纸零件强度校核工具",
                "version": "1.0",
                "total_parts": len(self.parts),
                "total_checks": len(self.results),
                "safe_count": sum(1 for r in self.results if r.is_safe),
                "unsafe_count": sum(1 for r in self.results if not r.is_safe)
            },
            "results": [
                {
                    "part_id": r.part_id,
                    "part_name": r.part_name,
                    "load_type": r.load_type.value,
                    "stress_analysis": {
                        "max_normal_stress": round(r.max_normal_stress, 2),
                        "max_shear_stress": round(r.max_shear_stress, 2),
                        "equivalent_stress": round(r.equivalent_stress, 2),
                        "allowable_stress": round(r.allowable_stress, 2),
                        "stress_distribution": {k: round(v, 2) for k, v in r.stress_distribution.items()}
                    },
                    "safety_assessment": {
                        "safety_factor": round(r.safety_factor, 2),
                        "is_safe": r.is_safe,
                        "utilization_ratio": round(r.utilization_ratio, 2),
                        "failure_mode": r.failure_mode
                    },
                    "recommendations": r.recommendations
                }
                for r in self.results
            ]
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    def _generate_csv_report(self, output_path: str):
        """生成CSV格式报告"""
        with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                '零件编号', '零件名称', '载荷类型',
                '最大正应力(MPa)', '最大剪切应力(MPa)', '相当应力(MPa)',
                '许用应力(MPa)', '安全系数', '是否安全', '利用率(%)',
                '失效模式', '建议'
            ])

            for r in self.results:
                writer.writerow([
                    r.part_id,
                    r.part_name,
                    r.load_type.value,
                    round(r.max_normal_stress, 2),
                    round(r.max_shear_stress, 2),
                    round(r.equivalent_stress, 2),
                    round(r.allowable_stress, 2),
                    round(r.safety_factor, 2),
                    '安全' if r.is_safe else '不安全',
                    round(r.utilization_ratio, 2),
                    r.failure_mode,
                    '; '.join(r.recommendations)
                ])

    def _generate_txt_report(self, output_path: str):
        """生成文本格式报告"""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("              机械图纸零件强度校核报告\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"零件总数: {len(self.parts)}\n")
            f.write(f"校核总数: {len(self.results)}\n")
            f.write(f"安全数量: {sum(1 for r in self.results if r.is_safe)}\n")
            f.write(f"不安全数量: {sum(1 for r in self.results if not r.is_safe)}\n")
            f.write("\n" + "-" * 80 + "\n\n")

            for i, r in enumerate(self.results, 1):
                f.write(f"【校核 {i}】\n")
                f.write(f"零件编号: {r.part_id}\n")
                f.write(f"零件名称: {r.part_name}\n")
                f.write(f"载荷类型: {r.load_type.value}\n")
                f.write("\n应力分析:\n")
                f.write(f"  - 最大正应力: {r.max_normal_stress:.2f} MPa\n")
                f.write(f"  - 最大剪切应力: {r.max_shear_stress:.2f} MPa\n")
                f.write(f"  - 相当应力: {r.equivalent_stress:.2f} MPa\n")
                f.write(f"  - 许用应力: {r.allowable_stress:.2f} MPa\n")

                if r.stress_distribution:
                    f.write("  应力分布:\n")
                    for k, v in r.stress_distribution.items():
                        f.write(f"    {k}: {v:.2f} MPa\n")

                f.write("\n安全评估:\n")
                f.write(f"  - 安全系数: {r.safety_factor:.2f}\n")
                f.write(f"  - 是否安全: {'是' if r.is_safe else '否'}\n")
                f.write(f"  - 利用率: {r.utilization_ratio:.2f}%\n")
                f.write(f"  - 失效模式: {r.failure_mode}\n")

                f.write("\n建议:\n")
                for rec in r.recommendations:
                    f.write(f"  - {rec}\n")

                f.write("\n" + "-" * 80 + "\n\n")

            f.write("=" * 80 + "\n")
            f.write("报告结束\n")


class DrawingDataParser:
    """图纸数据解析器"""

    @staticmethod
    def parse_dxf_dimensions(file_path: str) -> List[Dict]:
        """解析DXF文件中的尺寸数据"""
        dimensions = []
        return dimensions

    @staticmethod
    def parse_spreadsheet(file_path: str) -> List[Dict]:
        """从电子表格解析尺寸数据"""
        pass

    @staticmethod
    def create_template_json(output_path: str):
        """创建零件数据模板JSON"""
        template = {
            "parts": [
                {
                    "part_id": "PART001",
                    "part_name": "示例零件1",
                    "material_code": "Q235",
                    "geometry_type": "circular",
                    "safety_factor": 1.5,
                    "dimensions": {
                        "diameter": 50,
                        "inner_diameter": 30,
                        "length": 500
                    },
                    "loads": [
                        {
                            "load_type": "tension",
                            "force": 50000,
                            "location": "center"
                        }
                    ]
                },
                {
                    "part_id": "PART002",
                    "part_name": "示例零件2",
                    "material_code": "45钢",
                    "geometry_type": "rectangular",
                    "safety_factor": 1.5,
                    "dimensions": {
                        "width": 40,
                        "height": 80,
                        "thickness": 5,
                        "length": 1000
                    },
                    "loads": [
                        {
                            "load_type": "bending",
                            "force": 10000,
                            "moment": 1000000,
                            "location": "center"
                        }
                    ]
                }
            ]
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(template, f, ensure_ascii=False, indent=2)


def main():
    """主函数"""
    print("=" * 60)
    print("机械图纸零件强度校核工具 v1.0")
    print("=" * 60)
    print()

    print("【示例1】直接定义零件进行校核")
    print("-" * 40)

    circular_part = MechanicalPart(
        part_id="SHAFT-001",
        part_name="传动轴",
        material_code="45钢",
        geometry_type="circular",
        dimensions=GeometryDimensions(
            diameter=60,
            inner_diameter=0,
            length=800
        ),
        safety_factor=1.5
    )

    circular_part.add_load(LoadCondition(
        load_type=LoadType.TORSION,
        force=0,
        torque=500000
    ))

    i_section_part = MechanicalPart(
        part_id="BEAM-001",
        part_name="悬臂梁",
        material_code="Q345",
        geometry_type="i_section",
        dimensions=GeometryDimensions(
            height=300,
            flange_width=150,
            web_thickness=8,
            flange_thickness=12,
            length=2000
        ),
        safety_factor=1.5
    )

    i_section_part.add_load(LoadCondition(
        load_type=LoadType.BENDING,
        force=50000,
        moment=100000000,
        location="free_end"
    ))

    checker = BatchStrengthChecker()
    checker.add_part(circular_part)
    checker.add_part(i_section_part)

    results = checker.run_batch_check()

    for result in results:
        print(f"\n零件: {result.part_name} ({result.part_id})")
        print(f"载荷类型: {result.load_type.value}")
        print(f"相当应力: {result.equivalent_stress:.2f} MPa")
        print(f"许用应力: {result.allowable_stress:.2f} MPa")
        print(f"安全系数: {result.safety_factor:.2f}")
        print(f"状态: {'✓ 安全' if result.is_safe else '✗ 不安全'}")
        print(f"利用率: {result.utilization_ratio:.1f}%")
        print(f"建议: {', '.join(result.recommendations)}")

    print("\n" + "=" * 60)
    print("【生成报告】")
    checker.generate_report("strength_report.json", "json")
    checker.generate_report("strength_report.csv", "csv")
    checker.generate_report("strength_report.txt", "txt")
    print("报告已生成: strength_report.json, strength_report.csv, strength_report.txt")

    DrawingDataParser.create_template_json("parts_template.json")
    print("零件数据模板已创建: parts_template.json")

    print("\n" + "=" * 60)
    print("【可用材料】")
    for code in MaterialDatabase.list_materials():
        mat = MaterialDatabase.get_material(code)
        print(f"{code}: {mat.name} (σ_s={mat.yield_strength}MPa, σ_b={mat.ultimate_strength}MPa)")

    print("\n" + "=" * 60)
    print("使用说明:")
    print("1. 编辑 parts_template.json 添加零件数据")
    print("2. 使用 checker.load_parts_from_json('parts.json') 加载零件")
    print("3. 使用 checker.run_batch_check() 执行批量校核")
    print("4. 使用 checker.generate_report('report.json') 生成报告")


if __name__ == "__main__":
    main()
