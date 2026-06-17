from Robotic_Arm.rm_ctypes_wrap import rm_peripheral_read_write_params_t


OMNIPICKER_PORT = 1
OMNIPICKER_DEVICE_ID = 0x01
OMNIPICKER_COMMAND_START = 0x0A
OMNIPICKER_STATUS_START = 20
OMNIPICKER_STATUS_REGISTER_COUNT = 5
READ_METHOD_NOT_FOUND = -10001
READ_DATA_INVALID = -10002


def _bytes_to_registers(values, register_count):
    if len(values) == register_count:
        return [int(value) for value in values]

    if len(values) >= register_count * 2:
        registers = []
        for index in range(register_count):
            high_byte = int(values[index * 2]) & 0xFF
            low_byte = int(values[index * 2 + 1]) & 0xFF
            registers.append((high_byte << 8) | low_byte)
        return registers

    raise ValueError(f"expected {register_count} registers, got {len(values)} values")


def _normalize_read_result(result, register_count):
    if isinstance(result, tuple):
        if len(result) < 2:
            return READ_DATA_INVALID, []
        tag = int(result[0])
        data = result[1]
    else:
        tag = 0
        data = result

    if tag != 0:
        return tag, []

    if isinstance(data, int):
        return 0, [data]

    try:
        return 0, _bytes_to_registers(list(data), register_count)
    except (TypeError, ValueError):
        return READ_DATA_INVALID, []


class GripperZhiyuan():
    def __init__(self, robot):
        self.robot = robot
        # self.gripper_initial()

    def gripper_initial(self):
        self.robot.rm_set_tool_voltage(3)
        self.robot.rm_set_modbus_mode(OMNIPICKER_PORT, 115200, 10)
        write_params = rm_peripheral_read_write_params_t(
            port=OMNIPICKER_PORT,
            address=OMNIPICKER_COMMAND_START,
            device=OMNIPICKER_DEVICE_ID,
            num=6,
        )
        self.robot.rm_write_registers(write_params, [0x00,0x00,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0x01])
        return
     
    def Motor_Close(self):
        self.robot.rm_set_tool_voltage(0)
        self.robot.rm_close_modbus_mode(OMNIPICKER_PORT)

    def read_state(self):
        tag, values = self._read_status_registers()
        if tag != 0:
            return tag, {}

        if len(values) < OMNIPICKER_STATUS_REGISTER_COUNT:
            return READ_DATA_INVALID, {}

        return 0, {
            "error_code": values[0],
            "status": values[1],
            "position": values[2],
            "speed": values[3],
            "current": values[4],
        }

    def _read_status_registers(self):
        tag, values = self._read_registers(
            OMNIPICKER_STATUS_START,
            OMNIPICKER_STATUS_REGISTER_COUNT,
        )
        if tag == 0:
            return tag, values

        values = []
        for address in range(
            OMNIPICKER_STATUS_START,
            OMNIPICKER_STATUS_START + OMNIPICKER_STATUS_REGISTER_COUNT,
        ):
            single_tag, single_values = self._read_registers(address, 1)
            if single_tag != 0:
                return single_tag, []
            values.extend(single_values)

        return 0, values

    def _read_registers(self, address, register_count):
        if register_count > 1:
            return self._read_multiple_registers(address, register_count)

        return self._read_single_register(address)

    def _read_multiple_registers(self, address, register_count):
        last_error_tag = READ_METHOD_NOT_FOUND

        for method_name in (
            "rm_read_multiple_holding_registers",
            "rm_read_multiple_input_registers",
        ):
            method = getattr(self.robot, method_name, None)
            if method is None:
                continue

            params = rm_peripheral_read_write_params_t(
                port=OMNIPICKER_PORT,
                address=address,
                device=OMNIPICKER_DEVICE_ID,
                num=register_count,
            )
            try:
                tag, values = _normalize_read_result(method(params), register_count)
            except TypeError:
                continue
            if tag == 0:
                return tag, values
            last_error_tag = tag

        for method_name in (
            "Read_Multiple_Holding_Registers",
            "Read_Multiple_Input_Registers",
        ):
            method = getattr(self.robot, method_name, None)
            if method is None:
                continue

            try:
                tag, values = _normalize_read_result(
                    method(OMNIPICKER_PORT, address, register_count, OMNIPICKER_DEVICE_ID),
                    register_count,
                )
            except TypeError:
                continue
            if tag == 0:
                return tag, values
            last_error_tag = tag

        return last_error_tag, []

    def _read_single_register(self, address):
        last_error_tag = READ_METHOD_NOT_FOUND

        for method_name in (
            "rm_read_holding_registers",
            "rm_read_input_registers",
        ):
            method = getattr(self.robot, method_name, None)
            if method is None:
                continue

            params = rm_peripheral_read_write_params_t(
                port=OMNIPICKER_PORT,
                address=address,
                device=OMNIPICKER_DEVICE_ID,
                num=1,
            )
            try:
                tag, values = _normalize_read_result(method(params), 1)
            except TypeError:
                continue
            if tag == 0:
                return tag, values
            last_error_tag = tag

        for method_name in (
            "Get_Read_Holding_Registers",
            "Get_Read_Input_Registers",
        ):
            method = getattr(self.robot, method_name, None)
            if method is None:
                continue

            try:
                tag, values = _normalize_read_result(
                    method(OMNIPICKER_PORT, address, OMNIPICKER_DEVICE_ID),
                    1,
                )
            except TypeError:
                continue
            if tag == 0:
                return tag, values
            last_error_tag = tag

        return last_error_tag, []

    def gripper_velocity(self, v):
        v_1 = (v >> 24) & 0b11111111
        v_2 = (v >> 16) & 0b11111111
        v_3 = (v >> 8) & 0b11111111
        v_4 = v & 0b11111111
        self.robot.rm_write_registers(
            rm_peripheral_read_write_params_t(
                port=OMNIPICKER_PORT,
                address=OMNIPICKER_COMMAND_START,
                device=OMNIPICKER_DEVICE_ID,
                num=6,
            ),
            [v_1, v_2, v_3, v_4]
        )
        return

    def gripper_position(self, position):  # 设置夹爪的张开程度, 0为闭合，1为最大张开
        """
        控制夹爪的开合程度
        
        Args:
            position: 张开程度，范围[0, 1]
                     0 = 完全闭合
                     1 = 最大张开
        """
        # 限制参数范围在0-1之间
        if position > 1:
            position = 1
        if position < 0:
            position = 0

        # 将0-1映射到0-127的寄存器值（255*0.5）
        position = int(position * 255 * 0.5)
 
        self.robot.rm_write_registers(
            rm_peripheral_read_write_params_t(
                port=OMNIPICKER_PORT,
                address=OMNIPICKER_COMMAND_START,
                device=OMNIPICKER_DEVICE_ID,
                num=6,
            ),
            [0x00, position, 0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0xFF,0x00,0x01]
        )
        return


if __name__ == '__main__':
    import time
    g = Gripper()
    g.gripper_initial()
