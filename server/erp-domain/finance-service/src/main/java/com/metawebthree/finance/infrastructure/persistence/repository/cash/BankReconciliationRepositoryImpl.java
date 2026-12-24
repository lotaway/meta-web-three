package com.metawebthree.finance.infrastructure.persistence.repository.cash;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.metawebthree.finance.domain.entity.cash.BankReconciliation;
import com.metawebthree.finance.domain.repository.cash.BankReconciliationRepository;
import com.metawebthree.finance.infrastructure.persistence.converter.CashManagementConverter;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.BankReconciliationDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.BankReconciliationItemDO;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.BankReconciliationMapper;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.BankReconciliationItemMapper;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public class BankReconciliationRepositoryImpl implements BankReconciliationRepository {

    private final BankReconciliationMapper mapper;
    private final CashManagementConverter converter;
    private final BankReconciliationItemMapper itemMapper;

    public BankReconciliationRepositoryImpl(BankReconciliationMapper mapper, BankReconciliationItemMapper itemMapper, CashManagementConverter converter) {
        this.mapper = mapper;
        this.itemMapper = itemMapper;
        this.converter = converter;
    }

    @Override
    public Long save(BankReconciliation reconciliation) {
        BankReconciliationDO data = converter.toDO(reconciliation);
        mapper.insert(data);
        reconciliation.setId(data.getId());
        if (reconciliation.getItems() != null) {
            for (BankReconciliation.ReconciliationItem item : reconciliation.getItems()) {
                item.setReconciliationId(data.getId());
                itemMapper.insert(converter.toDO(item));
            }
        }
        return data.getId();
    }

    @Override
    public Optional<BankReconciliation> findById(Long id) {
        return Optional.ofNullable(mapper.selectById(id)).map(this::toEntity);
    }

    @Override
    public Optional<BankReconciliation> findByReconciliationNo(String reconciliationNo) {
        return Optional.ofNullable(mapper.selectOne(new LambdaQueryWrapper<BankReconciliationDO>()
                .eq(BankReconciliationDO::getReconciliationNo, reconciliationNo)))
                .map(this::toEntity);
    }

    @Override
    public List<BankReconciliation> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<BankReconciliationDO>()
                .orderByDesc(BankReconciliationDO::getCreatedAt))
                .stream().map(this::toEntity).toList();
    }

    @Override
    public List<BankReconciliation> findByBankAccountId(Long bankAccountId) {
        return mapper.selectList(new LambdaQueryWrapper<BankReconciliationDO>()
                .eq(BankReconciliationDO::getBankAccountId, bankAccountId)
                .orderByDesc(BankReconciliationDO::getStatementDate))
                .stream().map(this::toEntity).toList();
    }

    @Override
    public List<BankReconciliation> findByStatus(BankReconciliation.ReconciliationStatus status) {
        return mapper.selectList(new LambdaQueryWrapper<BankReconciliationDO>()
                .eq(BankReconciliationDO::getStatus, status.name())
                .orderByDesc(BankReconciliationDO::getCreatedAt))
                .stream().map(this::toEntity).toList();
    }

    @Override
    public void replaceItems(Long reconciliationId, List<BankReconciliation.ReconciliationItem> items) {
        itemMapper.delete(new LambdaQueryWrapper<BankReconciliationItemDO>()
                .eq(BankReconciliationItemDO::getReconciliationId, reconciliationId));
        if (items != null) {
            for (BankReconciliation.ReconciliationItem item : items) {
                item.setReconciliationId(reconciliationId);
                itemMapper.insert(converter.toDO(item));
            }
        }
    }

    @Override
    public List<BankReconciliation.ReconciliationItem> findItemsByReconciliationId(Long reconciliationId) {
        return itemMapper.selectList(new LambdaQueryWrapper<BankReconciliationItemDO>()
                .eq(BankReconciliationItemDO::getReconciliationId, reconciliationId)
                .orderByAsc(BankReconciliationItemDO::getItemDate)
                .orderByAsc(BankReconciliationItemDO::getId))
                .stream().map(converter::toEntity).toList();
    }

    private BankReconciliation toEntity(BankReconciliationDO data) {
        BankReconciliation entity = converter.toEntity(data);
        if (entity != null) entity.setItems(findItemsByReconciliationId(entity.getId()));
        return entity;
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
