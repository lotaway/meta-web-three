package com.metawebthree.finance.infrastructure.persistence.repository.cost;

import java.time.LocalDate;
import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.finance.domain.entity.cost.ActualCost;
import com.metawebthree.finance.domain.repository.cost.ActualCostRepository;
import com.metawebthree.finance.infrastructure.persistence.mapper.cost.ActualCostMapper;

@Repository
public class ActualCostRepositoryImpl implements ActualCostRepository {

    private final ActualCostMapper mapper;

    public ActualCostRepositoryImpl(ActualCostMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public ActualCost save(ActualCost actualCost) {
        if (actualCost.getId() == null) {
            actualCost.setId(IdWorker.getId());
        }
        if (mapper.selectById(actualCost.getId()) == null) {
            mapper.insert(actualCost);
        } else {
            mapper.updateById(actualCost);
        }
        return actualCost;
    }

    @Override
    public ActualCost findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public List<ActualCost> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<>());
    }

    @Override
    public List<ActualCost> findByProductCode(String productCode) {
        return mapper.selectList(new LambdaQueryWrapper<ActualCost>()
                .eq(ActualCost::getProductCode, productCode));
    }

    @Override
    public List<ActualCost> findByCostCenterId(Long costCenterId) {
        return mapper.selectList(new LambdaQueryWrapper<ActualCost>()
                .eq(ActualCost::getCostCenterId, costCenterId));
    }

    @Override
    public List<ActualCost> findByCostDateBetween(LocalDate startDate, LocalDate endDate) {
        LambdaQueryWrapper<ActualCost> query = new LambdaQueryWrapper<>();
        if (startDate != null) {
            query.ge(ActualCost::getCostDate, startDate);
        }
        if (endDate != null) {
            query.le(ActualCost::getCostDate, endDate);
        }
        return mapper.selectList(query);
    }

    @Override
    public List<ActualCost> findByProductionOrderNo(String productionOrderNo) {
        return mapper.selectList(new LambdaQueryWrapper<ActualCost>()
                .eq(ActualCost::getProductionOrderNo, productionOrderNo));
    }

    @Override
    public void delete(Long id) {
        mapper.deleteById(id);
    }
}
