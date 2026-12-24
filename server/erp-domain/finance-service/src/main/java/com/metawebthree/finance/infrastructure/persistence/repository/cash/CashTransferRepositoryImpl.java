package com.metawebthree.finance.infrastructure.persistence.repository.cash;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.metawebthree.finance.domain.entity.cash.CashTransfer;
import com.metawebthree.finance.domain.repository.cash.CashTransferRepository;
import com.metawebthree.finance.infrastructure.persistence.converter.CashManagementConverter;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashTransferDO;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.CashTransferMapper;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public class CashTransferRepositoryImpl implements CashTransferRepository {

    private final CashTransferMapper mapper;
    private final CashManagementConverter converter;

    public CashTransferRepositoryImpl(CashTransferMapper mapper, CashManagementConverter converter) {
        this.mapper = mapper;
        this.converter = converter;
    }

    @Override
    public Long save(CashTransfer transfer) {
        CashTransferDO data = converter.toDO(transfer);
        mapper.insert(data);
        transfer.setId(data.getId());
        return data.getId();
    }

    @Override
    public Optional<CashTransfer> findById(Long id) {
        return Optional.ofNullable(mapper.selectById(id)).map(converter::toEntity);
    }

    @Override
    public Optional<CashTransfer> findByTransferNo(String transferNo) {
        return Optional.ofNullable(mapper.selectOne(new LambdaQueryWrapper<CashTransferDO>()
                .eq(CashTransferDO::getTransferNo, transferNo)))
                .map(converter::toEntity);
    }

    @Override
    public List<CashTransfer> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<CashTransferDO>()
                .orderByDesc(CashTransferDO::getCreatedAt))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public List<CashTransfer> findByStatus(CashTransfer.CashTransferStatus status) {
        return mapper.selectList(new LambdaQueryWrapper<CashTransferDO>()
                .eq(CashTransferDO::getStatus, status.name())
                .orderByDesc(CashTransferDO::getCreatedAt))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public List<CashTransfer> findByFromAccountId(Long fromAccountId) {
        return mapper.selectList(new LambdaQueryWrapper<CashTransferDO>()
                .eq(CashTransferDO::getFromAccountId, fromAccountId))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public List<CashTransfer> findByToAccountId(Long toAccountId) {
        return mapper.selectList(new LambdaQueryWrapper<CashTransferDO>()
                .eq(CashTransferDO::getToAccountId, toAccountId))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public List<CashTransfer> findByFromAccountIdOrToAccountId(Long fromAccountId, Long toAccountId) {
        LambdaQueryWrapper<CashTransferDO> query = new LambdaQueryWrapper<>();
        if (fromAccountId == null && toAccountId == null) return List.of();
        if (fromAccountId == null) {
            query.eq(CashTransferDO::getToAccountId, toAccountId);
        } else if (toAccountId == null) {
            query.eq(CashTransferDO::getFromAccountId, fromAccountId);
        } else {
            query.eq(CashTransferDO::getFromAccountId, fromAccountId)
                    .or()
                    .eq(CashTransferDO::getToAccountId, toAccountId);
        }
        return mapper.selectList(query).stream().map(converter::toEntity).toList();
    }

    @Override
    public void update(CashTransfer transfer) {
        mapper.updateById(converter.toDO(transfer));
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }
}
