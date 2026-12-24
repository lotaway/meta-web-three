package com.metawebthree.finance.infrastructure.persistence.repository.cash;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.metawebthree.finance.domain.entity.cash.CashFlowForecast;
import com.metawebthree.finance.domain.repository.cash.CashFlowForecastRepository;
import com.metawebthree.finance.infrastructure.persistence.converter.CashManagementConverter;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashFlowForecastDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashFlowForecastItemDO;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.CashFlowForecastItemMapper;
import com.metawebthree.finance.infrastructure.persistence.mapper.cash.CashFlowForecastMapper;
import org.springframework.stereotype.Repository;

import java.math.BigDecimal;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

@Repository
public class CashFlowForecastRepositoryImpl implements CashFlowForecastRepository {

    private final CashFlowForecastMapper forecastMapper;
    private final CashFlowForecastItemMapper itemMapper;
    private final CashManagementConverter converter;

    public CashFlowForecastRepositoryImpl(CashFlowForecastMapper forecastMapper,
                                          CashFlowForecastItemMapper itemMapper,
                                          CashManagementConverter converter) {
        this.forecastMapper = forecastMapper;
        this.itemMapper = itemMapper;
        this.converter = converter;
    }

    @Override
    public Long save(CashFlowForecast forecast) {
        CashFlowForecastDO data = converter.toDO(forecast);
        forecastMapper.insert(data);
        forecast.setId(data.getId());
        return data.getId();
    }

    @Override
    public Optional<CashFlowForecast> findById(Long id) {
        return Optional.ofNullable(forecastMapper.selectById(id)).map(this::toEntityWithItems);
    }

    @Override
    public Optional<CashFlowForecast> findByForecastNo(String forecastNo) {
        return Optional.ofNullable(forecastMapper.selectOne(new LambdaQueryWrapper<CashFlowForecastDO>()
                .eq(CashFlowForecastDO::getForecastNo, forecastNo)))
                .map(this::toEntityWithItems);
    }

    @Override
    public Optional<CashFlowForecast> findLatestByVersionGroupId(String versionGroupId) {
        return Optional.ofNullable(forecastMapper.selectOne(new LambdaQueryWrapper<CashFlowForecastDO>()
                .eq(CashFlowForecastDO::getVersionGroupId, versionGroupId)
                .orderByDesc(CashFlowForecastDO::getVersionNumber)
                .last("LIMIT 1"))).map(this::toEntityWithItems);
    }

    @Override
    public List<CashFlowForecast> findVersionsByVersionGroupId(String versionGroupId) {
        return forecastMapper.selectList(new LambdaQueryWrapper<CashFlowForecastDO>()
                .eq(CashFlowForecastDO::getVersionGroupId, versionGroupId)
                .orderByDesc(CashFlowForecastDO::getVersionNumber))
                .stream().map(this::toEntityWithItems).toList();
    }

    @Override
    public List<CashFlowForecast> findAll() {
        return forecastMapper.selectList(new LambdaQueryWrapper<CashFlowForecastDO>()
                .orderByDesc(CashFlowForecastDO::getForecastDate))
                .stream().map(this::toEntityWithItems).toList();
    }

    @Override
    public List<CashFlowForecast> findByForecastDate(LocalDate forecastDate) {
        return forecastMapper.selectList(new LambdaQueryWrapper<CashFlowForecastDO>()
                .eq(CashFlowForecastDO::getForecastDate, forecastDate))
                .stream().map(this::toEntityWithItems).toList();
    }

    @Override
    public List<CashFlowForecast> findByDateRange(LocalDate startDate, LocalDate endDate) {
        LambdaQueryWrapper<CashFlowForecastDO> query = new LambdaQueryWrapper<>();
        if (startDate != null) query.ge(CashFlowForecastDO::getForecastDate, startDate);
        if (endDate != null) query.le(CashFlowForecastDO::getForecastDate, endDate);
        return forecastMapper.selectList(query.orderByDesc(CashFlowForecastDO::getForecastDate))
                .stream().map(this::toEntityWithItems).toList();
    }

    @Override
    public Long saveItem(CashFlowForecast.ForecastItem item) {
        CashFlowForecastItemDO data = converter.toDO(item);
        itemMapper.insert(data);
        item.setId(data.getId());
        return data.getId();
    }

    @Override
    public List<CashFlowForecast.ForecastItem> findItemsByForecastId(Long forecastId) {
        return itemMapper.selectList(new LambdaQueryWrapper<CashFlowForecastItemDO>()
                .eq(CashFlowForecastItemDO::getForecastId, forecastId)
                .orderByAsc(CashFlowForecastItemDO::getPredictedDate))
                .stream().map(converter::toEntity).toList();
    }

    @Override
    public void deleteById(Long id) {
        itemMapper.delete(new LambdaQueryWrapper<CashFlowForecastItemDO>()
                .eq(CashFlowForecastItemDO::getForecastId, id));
        forecastMapper.deleteById(id);
    }

    private CashFlowForecast toEntityWithItems(CashFlowForecastDO data) {
        CashFlowForecast entity = converter.toEntity(data);
        if (entity.getOpeningBalance() == null) {
            entity.setOpeningBalance(BigDecimal.ZERO);
        }
        entity.setPredictedInflow(BigDecimal.ZERO);
        entity.setPredictedOutflow(BigDecimal.ZERO);
        entity.setPredictedClosingBalance(entity.getOpeningBalance());
        LocalDateTime updatedAt = entity.getUpdatedAt();
        entity.setItems(new ArrayList<>());
        findItemsByForecastId(entity.getId()).forEach(entity::addItem);
        entity.setUpdatedAt(updatedAt);
        return entity;
    }
}
