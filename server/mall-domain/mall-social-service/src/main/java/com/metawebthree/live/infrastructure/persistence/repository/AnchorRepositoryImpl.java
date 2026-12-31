package com.metawebthree.live.infrastructure.persistence.repository;

import java.util.List;

import org.springframework.stereotype.Repository;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.live.domain.model.Anchor;
import com.metawebthree.live.domain.repository.AnchorRepository;
import com.metawebthree.live.infrastructure.persistence.mapper.AnchorMapper;

@Repository
public class AnchorRepositoryImpl implements AnchorRepository {

    private final AnchorMapper mapper;

    public AnchorRepositoryImpl(AnchorMapper mapper) {
        this.mapper = mapper;
    }

    @Override
    public Anchor save(Anchor anchor) {
        if (anchor.getId() == null) {
            anchor.setId(IdWorker.getId());
        }
        if (mapper.selectById(anchor.getId()) == null) {
            mapper.insert(anchor);
        } else {
            mapper.updateById(anchor);
        }
        return anchor;
    }

    @Override
    public Anchor findById(Long id) {
        return mapper.selectById(id);
    }

    @Override
    public Anchor findByUserId(Long userId) {
        if (userId == null) return null;
        return mapper.selectOne(new LambdaQueryWrapper<Anchor>()
                .eq(Anchor::getUserId, userId));
    }

    @Override
    public List<Anchor> findAll() {
        return mapper.selectList(new LambdaQueryWrapper<>());
    }

    @Override
    public void deleteById(Long id) {
        mapper.deleteById(id);
    }
}
