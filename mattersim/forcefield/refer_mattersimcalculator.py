class MatterSimCalculator(Calculator):
    """
    Deep calculator based on ase Calculator
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        potential: Potential = None,
        args_dict: dict = {},
        compute_stress: bool = True,
        stress_weight: float = GPa,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        external_electric_field: Optional[np.ndarray] = None,  # 添加电场参数
        **kwargs,
    ):
        """
        Args:
            potential (Potential): m3gnet.models.Potential
            compute_stress (bool): whether to calculate the stress
            stress_weight (float): the stress weight.
            external_electric_field (np.ndarray, optional): 外部电场向量 [Ex, Ey, Ez]，单位为 V/Å
            **kwargs:
        """
        super().__init__(**kwargs)
        if potential is None:
            self.potential = Potential.from_checkpoint(device=device, **kwargs)
        else:
            self.potential = potential
        self.compute_stress = compute_stress
        self.stress_weight = stress_weight
        self.args_dict = args_dict
        self.device = device
        self.external_electric_field = external_electric_field  # 保存电场参数

    # 保留其他现有方法不变...

    def calculate(
        self,
        atoms: Optional[Atoms] = None,
        properties: Optional[list] = None,
        system_changes: Optional[list] = None,
    ):
        # 现有代码保持不变...
        
        # 在模型计算完成后，处理电场影响
        if (self.potential.model_name == "graphormer" or self.potential.model_name == "geomformer"):
            raise NotImplementedError
        else:
            # 获取模型计算的原始结果
            energy = result["total_energy"].detach().cpu().numpy()[0]
            forces = result["forces"].detach().cpu().numpy()
            
            # 如果设置了外部电场，计算电场对能量和力的影响
            if self.external_electric_field is not None:
                # 获取原子电荷（这里假设原子电荷存储在atoms的某处或需要计算）
                # 注意：实际应用中需要确定原子电荷的来源
                charges = self._get_atomic_charges(atoms)
                
                # 计算电场引起的能量变化 ΔE = -q·E·r
                # 这里假设r是原子位置向量，q是原子电荷
                electric_energy = 0.0
                for i in range(len(atoms)):
                    # 计算电场对第i个原子的能量贡献
                    # 注意：这里的单位转换需要根据实际情况调整
                    electric_energy -= charges[i] * np.dot(self.external_electric_field, atoms.positions[i])
                
                # 计算电场引起的力变化 F = -∇(ΔE) = q·E
                # 注意：这里的单位转换需要根据实际情况调整
                electric_forces = np.zeros_like(forces)
                for i in range(len(atoms)):
                    electric_forces[i] = charges[i] * self.external_electric_field
                
                # 更新能量和力以包含电场的影响
                energy += electric_energy
                forces += electric_forces
            
            # 更新结果字典
            self.results.update(
                energy=energy,
                free_energy=energy,  # 这里假设自由能等于总能量
                forces=forces,
            )
        
        # 应力计算部分保持不变...
    
    def _get_atomic_charges(self, atoms):
        """
        获取原子电荷的辅助方法
        实际应用中需要根据具体情况实现，这里提供几个可能的实现方式
        """
        # 方法1：使用原子的初始电荷
        if hasattr(atoms, 'initial_charges') and atoms.initial_charges is not None:
            return atoms.initial_charges
            
        # 方法2：使用MatterSim模型预测的电荷（如果模型支持）
        # 注意：这需要模型能够输出电荷预测
        # if hasattr(self.potential, 'predict_charges'):
        #     return self.potential.predict_charges(atoms)
            
        # 方法3：使用默认电荷（例如基于元素类型）
        # 这是一个简化的示例，实际应用中需要更准确的电荷分配
        element_charges = {
            'H': 1.0, 'O': -2.0, 'C': 0.0,  # 示例值
            # 可以根据需要添加更多元素的默认电荷
        }
        
        charges = []
        for atom in atoms:
            # 使用元素符号查找电荷，默认为0
            charges.append(element_charges.get(atom.symbol, 0.0))
            
        return np.array(charges)
    
    # 添加设置电场的方法，方便运行时动态调整
    def set_external_electric_field(self, electric_field: np.ndarray):
        """
        设置外部电场
        
        Args:
            electric_field (np.ndarray): 电场向量 [Ex, Ey, Ez]，单位为 V/Å
        """
        self.external_electric_field = electric_field
        # 强制重新计算
        self.results = {}

# 示例用法：
from mattersim.forcefield.potential import MatterSimCalculator
from ase import Atoms
from mattersim.applications.moldyn import MolecularDynamics
import numpy as np

# 创建原子系统
atoms = Atoms(...)  # 替换为实际的原子结构

# 创建带有电场的计算器
calc = MatterSimCalculator.from_checkpoint(
    "mattersim-v1.0.0-1M",
    external_electric_field=np.array([0.0, 0.0, 1.0])  # 沿z轴的电场，强度为1 V/Å
)

# 将计算器附加到原子系统
atoms.set_calculator(calc)

# 设置并运行分子动力学模拟
md = MolecularDynamics(atoms=atoms, temperature=300, timestep=1.0)
md.run(n_steps=1000)

# 也可以在运行过程中动态更改电场
# calc.set_external_electric_field(np.array([0.0, 1.0, 0.0]))

'''
### 实现关键点说明
1. 电场参数集成 ：在 __init__ 方法中添加 external_electric_field 参数，并提供设置方法
2. 电荷获取 ：实现 _get_atomic_charges 方法获取原子电荷，这是计算电场影响的关键
3. 结果修改 ：在模型计算完成后，在更新 self.results 之前，插入电场影响的计算代码
4. 能量和力的修改 ：
   
   - 能量修正：ΔE = -q·E·r
   - 力的修正：F = q·E
5. 单位注意事项 ：实际实现中需要注意单位的一致性，确保计算结果正确
'''