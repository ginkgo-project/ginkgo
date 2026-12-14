// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <complex>
#include <memory>
#include <type_traits>

#include <gtest/gtest.h>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/workspace.hpp>
#include <ginkgo/core/matrix/dense.hpp>

#include "core/test/utils.hpp"
#include "core/test/utils/dummy_vector.hpp"


namespace {


struct DummyLogger : gko::log::Logger {
    DummyLogger()
        : gko::log::Logger(gko::log::Logger::linop_events_mask |
                           gko::log::Logger::linop_factory_events_mask)
    {}

    void on_linop_apply_started(const gko::LinOp*,
                                const gko::AbstractMultiVector*,
                                const gko::AbstractMultiVector*) const override
    {
        linop_apply_started++;
    }

    void on_linop_apply_completed(
        const gko::LinOp*, const gko::AbstractMultiVector*,
        const gko::AbstractMultiVector*) const override
    {
        linop_apply_completed++;
    }

    void on_linop_advanced_apply_started(
        const gko::LinOp*, const gko::AbstractMultiVector*,
        const gko::AbstractMultiVector*, const gko::AbstractMultiVector*,
        const gko::AbstractMultiVector*) const override
    {
        linop_advanced_apply_started++;
    }

    void on_linop_advanced_apply_completed(
        const gko::LinOp*, const gko::AbstractMultiVector*,
        const gko::AbstractMultiVector*, const gko::AbstractMultiVector*,
        const gko::AbstractMultiVector*) const override
    {
        linop_advanced_apply_completed++;
    }

    void on_linop_factory_generate_started(const gko::LinOpFactory*,
                                           const gko::LinOp*) const override
    {
        linop_factory_generate_started++;
    }

    void on_linop_factory_generate_completed(const gko::LinOpFactory*,
                                             const gko::LinOp*,
                                             const gko::LinOp*) const override
    {
        linop_factory_generate_completed++;
    }

    int mutable linop_apply_started = 0;
    int mutable linop_apply_completed = 0;
    int mutable linop_advanced_apply_started = 0;
    int mutable linop_advanced_apply_completed = 0;
    int mutable linop_factory_generate_started = 0;
    int mutable linop_factory_generate_completed = 0;
};


class AccessVector : public AbstractDummyVector<AccessVector> {
public:
    using AbstractDummyVector::AbstractDummyVector;

    static std::unique_ptr<AccessVector> create(
        std::shared_ptr<const gko::Executor> exec, gko::dim<2> size)
    {
        return AbstractDummyVector::create(exec, size, size,
                                           gko::precision::fp64);
    }


    void access() const { last_access = this->get_executor(); }

    mutable std::shared_ptr<const gko::Executor> last_access;
};


class DummyLinOp : public gko::LinOp,
                   public gko::EnableCloneable<DummyLinOp>,
                   public gko::EnableCreateMethod<DummyLinOp> {
public:
    DummyLinOp(std::shared_ptr<const gko::Executor> exec,
               gko::dim<2> size = gko::dim<2>{})
        : LinOp(exec, size)
    {}

    void convert_to(DummyLinOp* result) const override
    {
        result->set_size(this->get_size());
    }

    void move_to(DummyLinOp* result) override
    {
        result->set_size(this->get_size());
    }

    void access() const { last_access = this->get_executor(); }

    mutable std::shared_ptr<const gko::Executor> last_access;
    mutable std::shared_ptr<const gko::Executor> last_b_access;
    mutable std::shared_ptr<const gko::Executor> last_x_access;
    mutable std::shared_ptr<const gko::Executor> last_alpha_access;
    mutable std::shared_ptr<const gko::Executor> last_beta_access;

protected:
    void apply_impl(const gko::AbstractMultiVector* b,
                    gko::AbstractMultiVector* x) const override
    {
        this->access();
        dynamic_cast<const AccessVector*>(b)->access();
        dynamic_cast<const AccessVector*>(x)->access();
        last_b_access = b->get_executor();
        last_x_access = x->get_executor();
    }

    void apply_impl(const gko::AbstractMultiVector* alpha,
                    const gko::AbstractMultiVector* b,
                    const gko::AbstractMultiVector* beta,
                    gko::AbstractMultiVector* x) const override
    {
        this->access();
        dynamic_cast<const AccessVector*>(alpha)->access();
        dynamic_cast<const AccessVector*>(b)->access();
        dynamic_cast<const AccessVector*>(beta)->access();
        dynamic_cast<const AccessVector*>(x)->access();
        last_alpha_access = alpha->get_executor();
        last_b_access = b->get_executor();
        last_beta_access = beta->get_executor();
        last_x_access = x->get_executor();
    }
};


class LinOp : public ::testing::Test {
protected:
    LinOp()
        : ref{gko::ReferenceExecutor::create()},
          ref2{gko::ReferenceExecutor::create()},
          op{DummyLinOp::create(ref2, gko::dim<2>{3, 5})},
          alpha{AccessVector::create(ref, gko::dim<2>{1})},
          beta{AccessVector::create(ref, gko::dim<2>{1})},
          b{AccessVector::create(ref, gko::dim<2>{5, 4})},
          x{AccessVector::create(ref, gko::dim<2>{3, 4})},
          logger{std::make_shared<DummyLogger>()}
    {
        op->add_logger(logger);
    }

    std::shared_ptr<const gko::ReferenceExecutor> ref;
    std::shared_ptr<const gko::ReferenceExecutor> ref2;
    std::unique_ptr<DummyLinOp> op;
    std::unique_ptr<AccessVector> alpha;
    std::unique_ptr<AccessVector> beta;
    std::unique_ptr<AccessVector> b;
    std::unique_ptr<AccessVector> x;
    std::shared_ptr<DummyLogger> logger;
};


TEST_F(LinOp, CallsApplyImpl)
{
    op->apply(b, x);

    ASSERT_EQ(op->last_access, ref2);
}


TEST_F(LinOp, CallsExtendedApplyImpl)
{
    op->apply(alpha, b, beta, x);

    ASSERT_EQ(op->last_access, ref2);
}


TEST_F(LinOp, ApplyFailsOnWrongBSize)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{3, 4});

    ASSERT_THROW(op->apply(wrong, x), gko::DimensionMismatch);
}


TEST_F(LinOp, ApplyFailsOnWrongSolutionRows)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{5, 4});

    ASSERT_THROW(op->apply(b, wrong), gko::DimensionMismatch);
}


TEST_F(LinOp, ApplyFailsOnWrongSolutionColumns)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{3, 5});

    ASSERT_THROW(op->apply(b, wrong), gko::DimensionMismatch);
}


TEST_F(LinOp, ExtendedApplyFailsOnWrongBSize)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{3, 4});

    ASSERT_THROW(op->apply(alpha, wrong, beta, x), gko::DimensionMismatch);
}


TEST_F(LinOp, ExtendedApplyFailsOnWrongSolutionRows)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{5, 4});

    ASSERT_THROW(op->apply(alpha, b, beta, wrong), gko::DimensionMismatch);
}


TEST_F(LinOp, ExtendedApplyFailsOnWrongSolutionColumns)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{3, 5});

    ASSERT_THROW(op->apply(alpha, b, beta, wrong), gko::DimensionMismatch);
}


TEST_F(LinOp, ExtendedApplyFailsOnWrongAlphaDimension)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{2, 5});

    ASSERT_THROW(op->apply(wrong, b, beta, x), gko::DimensionMismatch);
}


TEST_F(LinOp, ExtendedApplyFailsOnWrongBetaDimension)
{
    auto wrong = AccessVector::create(ref, gko::dim<2>{2, 5});

    ASSERT_THROW(op->apply(alpha, b, wrong, x), gko::DimensionMismatch);
}


// For tests between different memory, check cuda/test/base/lin_op.cu
TEST_F(LinOp, ApplyDoesNotCopyBetweenSameMemory)
{
    op->apply(b, x);

    ASSERT_EQ(op->last_b_access, ref);
    ASSERT_EQ(op->last_x_access, ref);
}


TEST_F(LinOp, ApplyNoCopyBackBetweenSameMemory)
{
    op->apply(b, x);

    ASSERT_EQ(b->last_access, ref);
    ASSERT_EQ(x->last_access, ref);
}


TEST_F(LinOp, ExtendedApplyDoesNotCopyBetweenSameMemory)
{
    op->apply(alpha, b, beta, x);

    ASSERT_EQ(op->last_alpha_access, ref);
    ASSERT_EQ(op->last_b_access, ref);
    ASSERT_EQ(op->last_beta_access, ref);
    ASSERT_EQ(op->last_x_access, ref);
}


TEST_F(LinOp, ExtendedApplyNoCopyBackBetweenSameMemory)
{
    op->apply(alpha, b, beta, x);

    ASSERT_EQ(alpha->last_access, ref);
    ASSERT_EQ(b->last_access, ref);
    ASSERT_EQ(beta->last_access, ref);
    ASSERT_EQ(x->last_access, ref);
}


TEST_F(LinOp, ApplyUsesInitialGuessReturnsFalse)
{
    ASSERT_FALSE(op->apply_uses_initial_guess());
}


TEST_F(LinOp, ApplyIsLogged)
{
    auto before_logger = *logger;

    op->apply(b, x);

    ASSERT_EQ(logger->linop_apply_started,
              before_logger.linop_apply_started + 1);
    ASSERT_EQ(logger->linop_apply_completed,
              before_logger.linop_apply_completed + 1);
}


TEST_F(LinOp, AdvancedApplyIsLogged)
{
    auto before_logger = *logger;

    op->apply(alpha, b, beta, x);

    ASSERT_EQ(logger->linop_advanced_apply_started,
              before_logger.linop_advanced_apply_started + 1);
    ASSERT_EQ(logger->linop_advanced_apply_completed,
              before_logger.linop_advanced_apply_completed + 1);
}


GKO_BEGIN_DISABLE_DEPRECATION_WARNINGS


TEST_F(LinOp, SimpleApplyToDense)
{
    auto op = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{3, 5});
    auto b = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{5, 1});
    auto x = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{3, 1});

    EXPECT_NO_THROW(op->apply(b, x));
}


TEST_F(LinOp, AdvancedApplyToDense)
{
    auto op = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{3, 5});
    auto alpha = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{1, 1});
    auto beta = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{1, 1});
    auto b = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{5, 1});
    auto x = gko::matrix::Dense<>::create(this->ref, gko::dim<2>{3, 1});

    EXPECT_NO_THROW(op->apply(alpha, b, beta, x));
}


GKO_END_DISABLE_DEPRECATION_WARNINGS


template <typename T = int>
class DummyLinOpWithFactory : public gko::LinOp {
public:
    DummyLinOpWithFactory(std::shared_ptr<const gko::Executor> exec)
        : gko::LinOp(exec)
    {}

    GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory)
    {
        T GKO_FACTORY_PARAMETER_SCALAR(value, T{5});
    };
    GKO_ENABLE_LIN_OP_FACTORY(DummyLinOpWithFactory, parameters, Factory);
    GKO_ENABLE_BUILD_METHOD(Factory);

    DummyLinOpWithFactory(const Factory* factory,
                          gko::LinOpGenerateComponents components)
        : gko::LinOp(factory->get_executor(),
                     components.system_matrix->get_size()),
          parameters_{factory->get_parameters()},
          op_{std::move(components.system_matrix)},
          got_workspace{components.has_owned_workspace()}
    {}

    std::shared_ptr<const gko::LinOp> op_;
    bool got_workspace = false;

protected:
    void apply_impl(const gko::AbstractMultiVector* b,
                    gko::AbstractMultiVector* x) const override
    {}

    void apply_impl(const gko::AbstractMultiVector* alpha,
                    const gko::AbstractMultiVector* b,
                    const gko::AbstractMultiVector* beta,
                    gko::AbstractMultiVector* x) const override
    {}
};


class LinOpFactory : public ::testing::Test {
protected:
    LinOpFactory()
        : ref{gko::ReferenceExecutor::create()},
          logger{std::make_shared<DummyLogger>()}
    {}

    std::shared_ptr<const gko::ReferenceExecutor> ref;
    std::shared_ptr<DummyLogger> logger;
};


TEST_F(LinOpFactory, CreatesDefaultFactory)
{
    auto factory = DummyLinOpWithFactory<>::build().on(ref);

    ASSERT_EQ(factory->get_parameters().value, 5);
    ASSERT_EQ(factory->get_executor(), ref);
}


TEST_F(LinOpFactory, CreatesFactoryWithParameters)
{
    auto factory = DummyLinOpWithFactory<>::build().with_value(7).on(ref);

    ASSERT_EQ(factory->get_parameters().value, 7);
    ASSERT_EQ(factory->get_executor(), ref);
}


TEST_F(LinOpFactory, PassesParametersToLinOp)
{
    auto dummy = gko::share(DummyLinOp::create(ref, gko::dim<2>{3, 5}));
    auto factory = DummyLinOpWithFactory<>::build().with_value(6).on(ref);

    auto op = factory->generate(dummy);

    ASSERT_EQ(op->get_executor(), ref);
    ASSERT_EQ(op->get_parameters().value, 6);
    ASSERT_EQ(op->op_.get(), dummy.get());
}


TEST_F(LinOpFactory, FactoryGenerateIsLogged)
{
    auto before_logger = *logger;
    auto factory = DummyLinOpWithFactory<>::build().on(ref);
    factory->add_logger(logger);
    factory->generate(DummyLinOp::create(ref, gko::dim<2>{3, 5}));

    ASSERT_EQ(logger->linop_factory_generate_started,
              before_logger.linop_factory_generate_started + 1);
    ASSERT_EQ(logger->linop_factory_generate_completed,
              before_logger.linop_factory_generate_completed + 1);
}


TEST_F(LinOpFactory, WithLoggersWorksAndPropagates)
{
    auto before_logger = *logger;
    auto factory =
        DummyLinOpWithFactory<>::build().with_loggers(logger).on(ref);
    auto op = factory->generate(DummyLinOp::create(ref, gko::dim<2>{3, 3}));
    auto vec = AccessVector::create(ref, gko::dim<2>{3, 3});
    op->apply(vec, vec);

    ASSERT_EQ(logger->linop_factory_generate_started,
              before_logger.linop_factory_generate_started + 1);
    ASSERT_EQ(logger->linop_factory_generate_completed,
              before_logger.linop_factory_generate_completed + 1);
    ASSERT_EQ(logger->linop_apply_started,
              before_logger.linop_apply_started + 1);
    ASSERT_EQ(logger->linop_apply_completed,
              before_logger.linop_apply_completed + 1);
}


TEST_F(LinOpFactory, CopiesLinOpToOtherExecutor)
{
    auto ref2 = gko::ReferenceExecutor::create();
    auto dummy = gko::share(DummyLinOp::create(ref2, gko::dim<2>{3, 5}));
    auto factory = DummyLinOpWithFactory<>::build().with_value(6).on(ref);

    auto op = factory->generate(dummy);

    ASSERT_EQ(op->get_executor(), ref);
    ASSERT_EQ(op->get_parameters().value, 6);
    ASSERT_EQ(op->op_->get_executor(), ref);
    ASSERT_NE(op->op_.get(), dummy.get());
    ASSERT_TRUE(dynamic_cast<const DummyLinOp*>(op->op_.get()));
}


TEST_F(LinOpFactory, CopiesLinOpToOtherExecutorWithWorkspace)
{
    auto ref2 = gko::ReferenceExecutor::create();
    auto dummy = gko::share(DummyLinOp::create(ref2, gko::dim<2>{3, 5}));
    auto factory = DummyLinOpWithFactory<>::build().on(ref);

    auto op = factory->generate(dummy, gko::Workspace::create(ref));

    ASSERT_EQ(op->op_->get_executor(), ref);
    ASSERT_NE(op->op_.get(), dummy.get());
    ASSERT_TRUE(op->got_workspace);
}


TEST_F(LinOpFactory, ComponentsMoveAssignmentTakesOverTheWorkspace)
{
    auto dummy = gko::share(DummyLinOp::create(ref, gko::dim<2>{3, 3}));
    auto ws = gko::Workspace::create(ref);
    auto ws_ptr = ws.get();
    gko::LinOpGenerateComponents source{dummy, std::move(ws)};
    gko::LinOpGenerateComponents target{nullptr};

    target = std::move(source);

    ASSERT_EQ(target.system_matrix, dummy);
    ASSERT_TRUE(target.has_owned_workspace());
    ASSERT_EQ(target.take_owned_workspace().get(), ws_ptr);
}


// a class template, like most LinOps, with its reuse constructor and check
// private, so the macro's friend declaration is exercised
template <typename T = int>
class DummyReusableLinOp : public gko::LinOp {
public:
    DummyReusableLinOp(std::shared_ptr<const gko::Executor> exec)
        : gko::LinOp(exec)
    {}

    GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory)
    {
        T GKO_FACTORY_PARAMETER_SCALAR(value, T{5});
        bool GKO_FACTORY_PARAMETER_SCALAR(throw_on_reuse, false);
    };
    // defined below the macro, so the macro has to work with an incomplete type
    class reuse_data_type;
    GKO_ENABLE_LIN_OP_FACTORY_WITH_REUSE(DummyReusableLinOp, parameters,
                                         Factory, reuse_data_type);
    GKO_ENABLE_BUILD_METHOD(Factory);

    // records what the reuse constructor and the check saw
    class reuse_data_type : public gko::LinOpFactory::ReuseData {
    public:
        bool initialized = false;
        gko::dim<2> size{};
        int num_reuses = 0;
        mutable std::shared_ptr<const gko::Executor> last_checked_exec;
    };

    DummyReusableLinOp(const Factory* factory,
                       gko::LinOpGenerateComponents components)
        : gko::LinOp(factory->get_executor()),
          parameters_{factory->get_parameters()},
          op_{std::move(components.system_matrix)}
    {}

    std::shared_ptr<const gko::LinOp> op_;
    bool reused = false;
    bool got_workspace = false;

protected:
    void apply_impl(const gko::AbstractMultiVector* b,
                    gko::AbstractMultiVector* x) const override
    {}

    void apply_impl(const gko::AbstractMultiVector* alpha,
                    const gko::AbstractMultiVector* b,
                    const gko::AbstractMultiVector* beta,
                    gko::AbstractMultiVector* x) const override
    {}

private:
    DummyReusableLinOp(const Factory* factory,
                       gko::LinOpGenerateComponents components,
                       reuse_data_type& reuse_data)
        : gko::LinOp(factory->get_executor()),
          parameters_{factory->get_parameters()},
          op_{std::move(components.system_matrix)},
          got_workspace{components.has_owned_workspace()}
    {
        if (parameters_.throw_on_reuse) {
            throw gko::NotImplemented(__FILE__, __LINE__, "DummyReusableLinOp");
        }
        if (reuse_data.initialized) {
            reused = true;
            reuse_data.num_reuses++;
        } else {
            reuse_data.initialized = true;
            reuse_data.size = op_->get_size();
        }
    }

    static void check_reuse_consistent(const Factory*, const gko::LinOp* input,
                                       const reuse_data_type& reuse_data)
    {
        reuse_data.last_checked_exec = input->get_executor();
        if (reuse_data.initialized) {
            GKO_ASSERT_EQUAL_DIMENSIONS(input->get_size(), reuse_data.size);
        }
    }
};

using Reusable = DummyReusableLinOp<>;
using ReusableData = Reusable::reuse_data_type;


// a non-template LinOp (like Multigrid), with all constructors private
class DummyNonTemplateReusableLinOp : public gko::LinOp {
public:
    GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory){};
    class reuse_data_type : public gko::LinOpFactory::ReuseData {};
    GKO_ENABLE_LIN_OP_FACTORY_WITH_REUSE(DummyNonTemplateReusableLinOp,
                                         parameters, Factory, reuse_data_type);
    GKO_ENABLE_BUILD_METHOD(Factory);

    bool from_reuse_constructor = false;

protected:
    void apply_impl(const gko::AbstractMultiVector* b,
                    gko::AbstractMultiVector* x) const override
    {}

    void apply_impl(const gko::AbstractMultiVector* alpha,
                    const gko::AbstractMultiVector* b,
                    const gko::AbstractMultiVector* beta,
                    gko::AbstractMultiVector* x) const override
    {}

private:
    DummyNonTemplateReusableLinOp(const Factory* factory,
                                  gko::LinOpGenerateComponents)
        : gko::LinOp(factory->get_executor()),
          parameters_{factory->get_parameters()}
    {}

    DummyNonTemplateReusableLinOp(const Factory* factory,
                                  gko::LinOpGenerateComponents,
                                  reuse_data_type&)
        : gko::LinOp(factory->get_executor()),
          parameters_{factory->get_parameters()},
          from_reuse_constructor{true}
    {}

    static void check_reuse_consistent(const Factory*, const gko::LinOp*,
                                       const reuse_data_type&)
    {}
};


TEST_F(LinOpFactory, PlainFactoryGenerateReuseFallsBackToGenerate)
{
    auto dummy = gko::share(DummyLinOp::create(ref, gko::dim<2>{3, 5}));
    auto other_size = DummyLinOp::create(ref, gko::dim<2>{2, 2});
    auto factory = DummyLinOpWithFactory<>::build().with_value(6).on(ref);
    auto own_data = factory->create_empty_reuse_data();
    auto foreign_data = Reusable::build().on(ref)->create_empty_reuse_data();

    // reuse data of any kind is ignored
    for (auto data : {own_data.get(), foreign_data.get()}) {
        auto op = gko::as<DummyLinOpWithFactory<>>(
            factory->generate_reuse(dummy, *data));

        ASSERT_EQ(op->get_executor(), ref);
        ASSERT_EQ(op->get_parameters().value, 6);
        ASSERT_EQ(op->op_.get(), dummy.get());
    }
    ASSERT_FALSE(gko::as<ReusableData>(foreign_data.get())->initialized);
    ASSERT_NO_THROW(
        factory->check_reuse_consistent(other_size.get(), *own_data));
}


TEST_F(LinOpFactory, GenerateReuseIsLoggedAndPropagatesLoggers)
{
    auto before_logger = *logger;
    auto factory =
        DummyLinOpWithFactory<>::build().with_loggers(logger).on(ref);
    auto reuse_data = factory->create_empty_reuse_data();

    auto op = factory->generate_reuse(
        DummyLinOp::create(ref, gko::dim<2>{3, 5}), *reuse_data);
    auto in = AccessVector::create(ref, gko::dim<2>{5, 4});
    auto out = AccessVector::create(ref, gko::dim<2>{3, 4});
    op->apply(in, out);

    ASSERT_EQ(logger->linop_factory_generate_started,
              before_logger.linop_factory_generate_started + 1);
    ASSERT_EQ(logger->linop_factory_generate_completed,
              before_logger.linop_factory_generate_completed + 1);
    // exactly once: the loggers must not be added twice
    ASSERT_EQ(logger->linop_apply_started,
              before_logger.linop_apply_started + 1);
    ASSERT_EQ(logger->linop_apply_completed,
              before_logger.linop_apply_completed + 1);
}


TEST_F(LinOpFactory, GenerateReuseInitializesThenReuses)
{
    auto dummy = gko::share(DummyLinOp::create(ref, gko::dim<2>{3, 5}));
    auto factory = Reusable::build().with_value(6).on(ref);
    const gko::LinOpFactory* base_factory = factory.get();
    auto reuse_data = factory->create_empty_reuse_data();
    auto data = gko::as<ReusableData>(reuse_data.get());

    auto first = factory->generate_reuse(dummy, *reuse_data);
    // the reuse path is also taken through the base class
    auto second = base_factory->generate_reuse(dummy, *reuse_data);

    static_assert(
        std::is_same<decltype(first), std::unique_ptr<Reusable>>::value,
        "generate_reuse has to return the concrete LinOp type");
    ASSERT_FALSE(first->reused);
    ASSERT_EQ(first->get_parameters().value, 6);
    ASSERT_EQ(first->op_.get(), dummy.get());
    ASSERT_TRUE(gko::as<Reusable>(second.get())->reused);
    ASSERT_EQ(data->size, gko::dim<2>(3, 5));
    ASSERT_EQ(data->num_reuses, 1);
}


TEST_F(LinOpFactory, GenerateReuseChecksAndGeneratesOnFactoryExecutor)
{
    auto ref2 = gko::ReferenceExecutor::create();
    auto dummy = gko::share(DummyLinOp::create(ref2, gko::dim<2>{3, 5}));
    auto factory = Reusable::build().on(ref);
    auto reuse_data = factory->create_empty_reuse_data();

    auto op = factory->generate_reuse(dummy, *reuse_data);

    ASSERT_EQ(gko::as<ReusableData>(reuse_data.get())->last_checked_exec, ref);
    ASSERT_EQ(op->get_executor(), ref);
    ASSERT_EQ(op->op_->get_executor(), ref);
    ASSERT_NE(op->op_.get(), dummy.get());
}


TEST_F(LinOpFactory, FailedGenerateReuseKeepsReuseDataUsable)
{
    auto matching = gko::share(DummyLinOp::create(ref, gko::dim<2>{3, 5}));
    auto other_size = gko::share(DummyLinOp::create(ref, gko::dim<2>{2, 2}));
    auto factory = Reusable::build().on(ref);
    auto reuse_data = factory->create_empty_reuse_data();
    auto data = gko::as<ReusableData>(reuse_data.get());
    auto plain_data =
        DummyLinOpWithFactory<>::build().on(ref)->create_empty_reuse_data();
    auto throwing_factory = Reusable::build().with_throw_on_reuse(true).on(ref);
    throwing_factory->add_logger(logger);
    auto throwing_data = throwing_factory->create_empty_reuse_data();
    auto before_logger = *logger;

    // a throwing generation leaves empty reuse data empty
    ASSERT_THROW(throwing_factory->generate_reuse(matching, *throwing_data),
                 gko::NotImplemented);
    ASSERT_FALSE(gko::as<ReusableData>(throwing_data.get())->initialized);
    ASSERT_EQ(logger->linop_factory_generate_started,
              before_logger.linop_factory_generate_started + 1);
    ASSERT_EQ(logger->linop_factory_generate_completed,
              before_logger.linop_factory_generate_completed);
    // an inconsistent input and reuse data of another type are rejected
    factory->generate_reuse(matching, *reuse_data);
    ASSERT_THROW(factory->generate_reuse(other_size, *reuse_data),
                 gko::DimensionMismatch);
    ASSERT_THROW(factory->generate_reuse(matching, *plain_data),
                 gko::NotSupported);
    // and initialized reuse data stays usable
    ASSERT_EQ(data->num_reuses, 0);
    ASSERT_TRUE(factory->generate_reuse(matching, *reuse_data)->reused);
}


TEST_F(LinOpFactory, GenerateReuseHandsTheWorkspaceToTheGeneratedLinOp)
{
    auto dummy = gko::share(DummyLinOp::create(ref, gko::dim<2>{3, 5}));
    auto plain_factory = DummyLinOpWithFactory<>::build().on(ref);
    auto factory = Reusable::build().on(ref);
    const gko::LinOpFactory* base_factory = factory.get();
    auto plain_data = plain_factory->create_empty_reuse_data();
    auto reuse_data = factory->create_empty_reuse_data();

    auto plain = plain_factory->generate_reuse(dummy, *plain_data,
                                               gko::Workspace::create(ref));
    auto first = factory->generate_reuse(dummy, *reuse_data,
                                         gko::Workspace::create(ref));
    auto second = base_factory->generate_reuse(dummy, *reuse_data,
                                               gko::Workspace::create(ref));
    auto without_workspace = factory->generate_reuse(dummy, *reuse_data);

    static_assert(
        std::is_same<decltype(first), std::unique_ptr<Reusable>>::value,
        "generate_reuse has to return the concrete LinOp type");
    ASSERT_TRUE(gko::as<DummyLinOpWithFactory<>>(plain.get())->got_workspace);
    ASSERT_TRUE(first->got_workspace);
    ASSERT_FALSE(first->reused);
    ASSERT_TRUE(gko::as<Reusable>(second.get())->got_workspace);
    ASSERT_TRUE(gko::as<Reusable>(second.get())->reused);
    ASSERT_FALSE(without_workspace->got_workspace);
}


TEST_F(LinOpFactory, ReusableFactoryUsesMatchingConstructor)
{
    using NonTemplate = DummyNonTemplateReusableLinOp;
    auto dummy = gko::share(DummyLinOp::create(ref, gko::dim<2>{3, 5}));
    auto factory = NonTemplate::build().on(ref);
    auto reuse_data = factory->create_empty_reuse_data();

    auto generated = factory->generate(dummy);
    auto generated_reuse = factory->generate_reuse(dummy, *reuse_data);

    static_assert(std::is_same<decltype(generated_reuse),
                               std::unique_ptr<NonTemplate>>::value,
                  "generate_reuse has to return the concrete LinOp type");
    ASSERT_FALSE(generated->from_reuse_constructor);
    ASSERT_TRUE(generated_reuse->from_reuse_constructor);
}


template <typename Type>
class DummyLinOpWithType
    : public gko::LinOp,
      public gko::EnableCreateMethod<DummyLinOpWithType<Type>>,
      public gko::EnableAbsoluteComputation<
          gko::remove_complex<DummyLinOpWithType<Type>>> {
public:
    using absolute_type = gko::remove_complex<DummyLinOpWithType>;
    DummyLinOpWithType(std::shared_ptr<const gko::Executor> exec)
        : gko::LinOp(exec)
    {}

    DummyLinOpWithType(std::shared_ptr<const gko::Executor> exec,
                       gko::dim<2> size, Type value)
        : gko::LinOp(exec, size), value_(value)
    {}

    void compute_absolute_inplace() override { value_ = gko::abs(value_); }

    std::unique_ptr<absolute_type> compute_absolute() const override
    {
        return std::make_unique<absolute_type>(
            this->get_executor(), this->get_size(), gko::abs(value_));
    }

    Type get_value() const { return value_; }

protected:
    void apply_impl(const gko::AbstractMultiVector* b,
                    gko::AbstractMultiVector* x) const override
    {}

    void apply_impl(const gko::AbstractMultiVector* alpha,
                    const gko::AbstractMultiVector* b,
                    const gko::AbstractMultiVector* beta,
                    gko::AbstractMultiVector* x) const override
    {}

private:
    Type value_;
};


class EnableAbsoluteComputation : public ::testing::Test {
protected:
    using dummy_type = DummyLinOpWithType<std::complex<double>>;
    EnableAbsoluteComputation()
        : ref{gko::ReferenceExecutor::create()},
          op{dummy_type::create(ref, gko::dim<2>{1, 1},
                                std::complex<double>{-3.0, 4.0})}
    {}

    std::shared_ptr<const gko::ReferenceExecutor> ref;
    std::shared_ptr<dummy_type> op;
};


TEST_F(EnableAbsoluteComputation, InplaceAbsoluteOnConcreteType)
{
    op->compute_absolute_inplace();

    ASSERT_EQ(op->get_value(), std::complex<double>{5.0});
}


TEST_F(EnableAbsoluteComputation, OutplaceAbsoluteOnConcreteType)
{
    auto abs_op = op->compute_absolute();

    static_assert(
        std::is_same<decltype(abs_op),
                     std::unique_ptr<gko::remove_complex<dummy_type>>>::value,
        "Types must match.");
    ASSERT_EQ(abs_op->get_value(), 5.0);
}


TEST_F(EnableAbsoluteComputation, InplaceAbsoluteOnAbsoluteComputable)
{
    auto linop = gko::as<gko::LinOp>(op);

    gko::as<gko::AbsoluteComputable>(linop)->compute_absolute_inplace();

    ASSERT_EQ(gko::as<dummy_type>(linop)->get_value(),
              std::complex<double>{5.0});
}


TEST_F(EnableAbsoluteComputation, OutplaceAbsoluteOnAbsoluteComputable)
{
    auto abs_op = op->compute_absolute();

    static_assert(
        std::is_same<decltype(abs_op),
                     std::unique_ptr<gko::remove_complex<dummy_type>>>::value,
        "Types must match.");
    ASSERT_EQ(abs_op->get_value(), 5.0);
}


TEST_F(EnableAbsoluteComputation, ThrowWithoutAbsoluteComputableInterface)
{
    std::shared_ptr<gko::LinOp> linop = DummyLinOp::create(ref);

    ASSERT_THROW(gko::as<gko::AbsoluteComputable>(linop), gko::NotSupported);
}


}  // namespace
