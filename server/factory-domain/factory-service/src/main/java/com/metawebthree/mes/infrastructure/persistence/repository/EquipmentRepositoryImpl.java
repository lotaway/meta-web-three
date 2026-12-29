package com.metawebthree.mes.infrastructure.persistence.repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.metawebthree.mes.domain.entity.Equipment;
import com.metawebthree.mes.domain.repository.EquipmentRepository;
import com.metawebthree.mes.infrastructure.persistence.dataobject.EquipmentDO;
import com.metawebthree.mes.infrastructure.persistence.mapper.EquipmentMapper;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public class EquipmentRepositoryImpl implements EquipmentRepository {
    
    @Autowired
    private EquipmentMapper equipmentMapper;
    
    @Override
    public Optional<Equipment> findById(Long id) {
        EquipmentDO equipmentDO = equipmentMapper.selectById(id);
        return Optional.ofNullable(equipmentDO).map(this::toEntity);
    }
    
    @Override
    public Optional<Equipment> findByIdForUpdate(Long id) {
        LambdaQueryWrapper<EquipmentDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(EquipmentDO::getId, id).last("FOR UPDATE");
        return Optional.ofNullable(equipmentMapper.selectOne(wrapper)).map(this::toEntity);
    }

    @Override
    public Optional<Equipment> findByEquipmentCode(String equipmentCode) {
        LambdaQueryWrapper<EquipmentDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(EquipmentDO::getEquipmentCode, equipmentCode);
        EquipmentDO equipmentDO = equipmentMapper.selectOne(wrapper);
        return Optional.ofNullable(equipmentDO).map(this::toEntity);
    }
    
    @Override
    public List<Equipment> findByDigitalTwinDeviceCode(String deviceCode) {
        LambdaQueryWrapper<EquipmentDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(EquipmentDO::getDigitalTwinDeviceCode, deviceCode);
        return equipmentMapper.selectList(wrapper).stream().map(this::toEntity).toList();
    }

    @Override
    public List<Equipment> findAll() {
        return equipmentMapper.selectList(null).stream()
                .map(this::toEntity)
                .toList();
    }

    @Override
    public List<Equipment> findByWorkshopId(String workshopId) {
        LambdaQueryWrapper<EquipmentDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(EquipmentDO::getWorkshopId, workshopId);
        List<EquipmentDO> doList = equipmentMapper.selectList(wrapper);
        return doList.stream().map(this::toEntity).collect(java.util.stream.Collectors.toList());
    }
    
    @Override
    public List<Equipment> findByStatusCode(String statusCode) {
        LambdaQueryWrapper<EquipmentDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(EquipmentDO::getStatus, statusCode);
        List<EquipmentDO> doList = equipmentMapper.selectList(wrapper);
        return doList.stream().map(this::toEntity).collect(java.util.stream.Collectors.toList());
    }
    
    @Override
    public List<Equipment> findByWorkstationId(String workstationId) {
        LambdaQueryWrapper<EquipmentDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(EquipmentDO::getWorkstationId, workstationId);
        List<EquipmentDO> doList = equipmentMapper.selectList(wrapper);
        return doList.stream().map(this::toEntity).collect(java.util.stream.Collectors.toList());
    }
    
    @Override
    public List<Equipment> findByEquipmentTypeId(Long equipmentTypeId) {
        LambdaQueryWrapper<EquipmentDO> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(EquipmentDO::getEquipmentTypeId, equipmentTypeId);
        List<EquipmentDO> doList = equipmentMapper.selectList(wrapper);
        return doList.stream().map(this::toEntity).collect(java.util.stream.Collectors.toList());
    }
    
    @Override
    public Equipment save(Equipment equipment) {
        EquipmentDO equipmentDO = toDO(equipment);
        if (equipment.getId() == null) {
            equipmentMapper.insert(equipmentDO);
            equipment.setId(equipmentDO.getId());
        } else {
            equipmentMapper.updateById(equipmentDO);
        }
        return equipment;
    }
    
    @Override
    public void update(Equipment equipment) {
        if (equipment.getId() != null) {
            EquipmentDO equipmentDO = toDO(equipment);
            equipmentMapper.updateById(equipmentDO);
        }
    }
    
    @Override
    public void deleteById(Long id) {
        equipmentMapper.deleteById(id);
    }
    
    private Double toDouble(java.math.BigDecimal value) {
        return value == null ? null : value.doubleValue();
    }

    private java.math.BigDecimal toBigDecimal(Double value) {
        return value == null ? null : java.math.BigDecimal.valueOf(value);
    }

    private Equipment toEntity(EquipmentDO doObj) {
        if (doObj == null) {
            return null;
        }
        Equipment entity = new Equipment();
        entity.setId(doObj.getId());
        entity.setEquipmentCode(doObj.getEquipmentCode());
        entity.setEquipmentName(doObj.getEquipmentName());
        entity.setEquipmentTypeId(doObj.getEquipmentTypeId());
        entity.setEquipmentTypeCode(doObj.getEquipmentType());
        entity.setWorkshopId(doObj.getWorkshopId());
        entity.setWorkstationId(doObj.getWorkstationId());
        entity.setStatusCode(doObj.getStatus());
        entity.setStatusConfigId(doObj.getStatusConfigId());
        entity.setUtilizationRate(doObj.getUtilizationRate() != null ? doObj.getUtilizationRate().doubleValue() : null);
        entity.setTodayOutput(doObj.getTodayOutput());
        entity.setCurrentTaskNo(doObj.getCurrentTaskNo());
        entity.setLastMaintenanceTime(doObj.getLastMaintenanceTime());
        entity.setNextMaintenanceTime(doObj.getNextMaintenanceTime());
        entity.setTotalRunningSeconds(doObj.getTotalRunningSeconds());
        entity.setTotalIdleSeconds(doObj.getTotalIdleSeconds());
        entity.setTotalDowntimeSeconds(doObj.getTotalDowntimeSeconds());
        entity.setDigitalTwinDeviceCode(doObj.getDigitalTwinDeviceCode());
        entity.setPositionX(toDouble(doObj.getPositionX()));
        entity.setPositionY(toDouble(doObj.getPositionY()));
        entity.setPositionZ(toDouble(doObj.getPositionZ()));
        entity.setRotationY(toDouble(doObj.getRotationY()));
        entity.setIpAddress(doObj.getIpAddress());
        entity.setMacAddress(doObj.getMacAddress());
        entity.setMqttTopic(doObj.getMqttTopic());
        entity.setLastHeartbeat(doObj.getLastHeartbeat());
        entity.setCreatedAt(doObj.getCreatedAt());
        entity.setUpdatedAt(doObj.getUpdatedAt());
        return entity;
    }
    
    private EquipmentDO toDO(Equipment entity) {
        if (entity == null) {
            return null;
        }
        EquipmentDO doObj = new EquipmentDO();
        doObj.setId(entity.getId());
        doObj.setEquipmentCode(entity.getEquipmentCode());
        doObj.setEquipmentName(entity.getEquipmentName());
        doObj.setEquipmentTypeId(entity.getEquipmentTypeId());
        doObj.setEquipmentType(entity.getEquipmentTypeCode());
        doObj.setWorkshopId(entity.getWorkshopId());
        doObj.setWorkstationId(entity.getWorkstationId());
        doObj.setStatus(entity.getStatusCode());
        doObj.setStatusConfigId(entity.getStatusConfigId());
        doObj.setUtilizationRate(toBigDecimal(entity.getUtilizationRate()));
        doObj.setTodayOutput(entity.getTodayOutput());
        doObj.setCurrentTaskNo(entity.getCurrentTaskNo());
        doObj.setLastMaintenanceTime(entity.getLastMaintenanceTime());
        doObj.setNextMaintenanceTime(entity.getNextMaintenanceTime());
        doObj.setTotalRunningSeconds(entity.getTotalRunningSeconds());
        doObj.setTotalIdleSeconds(entity.getTotalIdleSeconds());
        doObj.setTotalDowntimeSeconds(entity.getTotalDowntimeSeconds());
        doObj.setDigitalTwinDeviceCode(entity.getDigitalTwinDeviceCode());
        doObj.setPositionX(toBigDecimal(entity.getPositionX()));
        doObj.setPositionY(toBigDecimal(entity.getPositionY()));
        doObj.setPositionZ(toBigDecimal(entity.getPositionZ()));
        doObj.setRotationY(toBigDecimal(entity.getRotationY()));
        doObj.setIpAddress(entity.getIpAddress());
        doObj.setMacAddress(entity.getMacAddress());
        doObj.setMqttTopic(entity.getMqttTopic());
        doObj.setLastHeartbeat(entity.getLastHeartbeat());
        doObj.setCreatedAt(entity.getCreatedAt());
        doObj.setUpdatedAt(entity.getUpdatedAt());
        return doObj;
    }
}