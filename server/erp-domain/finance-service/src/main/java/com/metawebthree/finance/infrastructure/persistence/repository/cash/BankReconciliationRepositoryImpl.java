package com.metawebthree.finance.infrastructure.persistence.repository.cash;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.metawebthree.finance.domain.entity.cash.BankReconciliation;
import com.metawebthree.finance.domain.repository.cash.BankReconciliationRepository;
import com.metawebthree.finance.infrastructure.persistence.converter.CashManagementConverter;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.BankReconciliationDO;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.BankReconciliationMapper;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public class BankReconciliationRepositoryImpl implements BankReconciliationRepository {

    private final BankReconciliationMapper mapper;
    private final CashManagementConverter converter;

    public BankReconciliationRepositoryImpl(BankReconciliationMapper mapper, CashManagementConverter converter) {
        this.mapper = mapper;
        this.converter = converter;
    }

    @Override
    public Long save(BankReconciliation reconciliation) {
        BankReconciliationDO data = converter.toDO(reconciliation);
        mapper.insert(data);
        reconciliation.setId(data.getId());
        return data.getId();
    }

    @Override
    public Optional<BankReconciliation> findById(Long id) {
        return Optional.ofNullable(mapper.selectById(id)).map(converter::toEntity);
    }

    @Override
    public Optional<BankReconciliation> findByReconciliationNo(String reconciliationNo) {
        return Optional.ofNullable(mapper.selectOne(new LambdaQueryWrapper<BankReconciliationDO>()
                .eq(BankReconciliationDO::getReconciliationNo, reconciliationNo)))
                .map(converter::toEntity);
    }

    @Override
    public List<BankReconciliation> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<BankReconciliationDO>()
                .orderByDesc(BankReconciliationDO::getCreatedAt))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public List<BankReconciliation> findByBankAccountId(Long bankAccountId) {
        return mapper.selectList(new LambdaQueryWrapper<BankReconciliationDO>()
                .eq(BankReconciliationDO::getBankAccountId, bankAccountId)
                .orderByDesc(BankReconciliationDO::getStatementDate))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public List<BankReconciliation> findByStatus(BankReconciliation.ReconciliationStatus status) {
        return mapper.selectList(new LambdaQueryWrapper<BankReconciliationDO>()
                .eq(BankReconciliationDO::getStatus, status.name())
                .orderByDesc(BankReconciliationDO::getCreatedAt))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public void update(BankReconciliation reconciliation) {
        mapper.updateById(converter.toDO(reconciliation));
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }
}
