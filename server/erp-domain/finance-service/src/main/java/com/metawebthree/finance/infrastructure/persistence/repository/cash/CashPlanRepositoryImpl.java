package com.metawebthree.finance.infrastructure.persistence.repository.cash;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.metawebthree.finance.domain.entity.cash.CashPlan;
import com.metawebthree.finance.domain.entity.cash.CashPlanLine;
import com.metawebthree.finance.domain.repository.cash.CashPlanRepository;
import com.metawebthree.finance.infrastructure.persistence.converter.CashManagementConverter;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashPlanDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashPlanLineDO;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.CashPlanLineMapper;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.CashPlanMapper;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public class CashPlanRepositoryImpl implements CashPlanRepository {

    private final CashPlanMapper planMapper;
    private final CashPlanLineMapper lineMapper;
    private final CashManagementConverter converter;

    public CashPlanRepositoryImpl(CashPlanMapper planMapper, CashPlanLineMapper lineMapper,
                                  CashManagementConverter converter) {
        this.planMapper = planMapper;
        this.lineMapper = lineMapper;
        this.converter = converter;
    }

    @Override
    public Long save(CashPlan cashPlan) {
        CashPlanDO data = converter.toDO(cashPlan);
        planMapper.insert(data);
        cashPlan.setId(data.getId());
        return data.getId();
    }

    @Override
    public void update(CashPlan cashPlan) {
        planMapper.updateById(converter.toDO(cashPlan));
    }

    @Override
    public Optional<CashPlan> findById(Long id) {
        return Optional.ofNullable(planMapper.selectById(id)).map(this::toEntityWithLines);
    }

    @Override
    public Optional<CashPlan> findByPlanCode(String planCode) {
        return Optional.ofNullable(planMapper.selectOne(new LambdaQueryWrapper<CashPlanDO>()
                .eq(CashPlanDO::getPlanCode, planCode)))
                .map(this::toEntityWithLines);
    }

    @Override
    public List<CashPlan> findAll() {
        return planMapper.selectList(new LambdaQueryWrapper<CashPlanDO>()
                .orderByDesc(CashPlanDO::getCreatedAt))
                .stream().map(this::toEntityWithLines).toList();
    }

    @Override
    public List<CashPlan> findByStatus(CashPlan.CashPlanStatus status) {
        return planMapper.selectList(new LambdaQueryWrapper<CashPlanDO>()
                .eq(CashPlanDO::getStatus, status.name())
                .orderByDesc(CashPlanDO::getCreatedAt))
                .stream().map(this::toEntityWithLines).toList();
    }

    @Override
    public List<CashPlan> findByDepartmentId(Long departmentId) {
        return planMapper.selectList(new LambdaQueryWrapper<CashPlanDO>()
                .eq(CashPlanDO::getDepartmentId, departmentId))
                .stream().map(this::toEntityWithLines).toList();
    }

    @Override
    public List<CashPlan> findByPeriod(CashPlan.CashPlanPeriod period) {
        return planMapper.selectList(new LambdaQueryWrapper<CashPlanDO>()
                .eq(CashPlanDO::getPeriod, period.name()))
                .stream().map(this::toEntityWithLines).toList();
    }

    @Override
    public void deleteById(Long id) {
        planMapper.deleteById(id);
    }

    @Override
    public Long saveLine(CashPlanLine line) {
        CashPlanLineDO data = converter.toDO(line);
        lineMapper.insert(data);
        line.setId(data.getId());
        return data.getId();
    }

    @Override
    public List<CashPlanLine> findLinesByCashPlanId(Long cashPlanId) {
        return lineMapper.selectList(new LambdaQueryWrapper<CashPlanLineDO>()
                .eq(CashPlanLineDO::getCashPlanId, cashPlanId)
                .orderByAsc(CashPlanLineDO::getSort))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public void replaceLines(Long cashPlanId, List<CashPlanLine> lines) {
        lineMapper.delete(new LambdaQueryWrapper<CashPlanLineDO>()
                .eq(CashPlanLineDO::getCashPlanId, cashPlanId));
        if (lines != null) lines.forEach(this::saveLine);
    }

    @Override
    public void deleteLine(Long lineId) {
        lineMapper.deleteById(lineId);
    }

    private CashPlan toEntityWithLines(CashPlanDO data) {
        CashPlan entity = converter.toEntity(data);
        entity.setLines(findLinesByCashPlanId(entity.getId()));
        return entity;
    }
}
